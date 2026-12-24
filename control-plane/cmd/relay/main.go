// Command relay runs the control plane.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracehttp"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"

	"github.com/aaditya0602/relay/control-plane/internal/api"
	"github.com/aaditya0602/relay/control-plane/internal/config"
	"github.com/aaditya0602/relay/control-plane/internal/jobs"
	"github.com/aaditya0602/relay/control-plane/internal/metrics"
	"github.com/aaditya0602/relay/control-plane/internal/registry"
	"github.com/aaditya0602/relay/control-plane/internal/scheduler"
)

const drainTimeout = 20 * time.Second

func main() {
	path := flag.String("config", "", "YAML config file (defaults apply without one)")
	check := flag.Bool("healthcheck", false, "probe the local server's /healthz and exit")
	flag.Parse()

	if *check {
		if err := healthcheck(*path); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	log := slog.New(slog.NewJSONHandler(os.Stdout, nil))
	if err := run(*path, log); err != nil {
		log.Error("exiting", "error", err)
		os.Exit(1)
	}
}

func healthcheck(path string) error {
	// Only the listen address is needed, so a missing secret does not matter here.
	cfg, _ := config.Load(path)
	_, port, err := net.SplitHostPort(cfg.Listen)
	if err != nil {
		return err
	}
	c := http.Client{Timeout: 3 * time.Second}
	res, err := c.Get("http://" + net.JoinHostPort("127.0.0.1", port) + "/healthz")
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return errors.New(res.Status)
	}
	return nil
}

func run(path string, log *slog.Logger) error {
	cfg, err := config.Load(path)
	if err != nil {
		return err
	}
	signals, stopSignals := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stopSignals()

	if os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT") != "" {
		// The exporter reads the endpoint and other OTEL_EXPORTER_* settings itself.
		exporter, err := otlptracehttp.New(signals)
		if err != nil {
			return err
		}
		tp := sdktrace.NewTracerProvider(sdktrace.WithBatcher(exporter),
			sdktrace.WithResource(resource.NewSchemaless(attribute.String("service.name", "relay-control-plane"))))
		otel.SetTracerProvider(tp)
		otel.SetTextMapPropagator(propagation.TraceContext{})
		defer func() {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if err := tp.Shutdown(ctx); err != nil {
				log.Warn("flushing traces", "error", err)
			}
		}()
	}

	promReg := prometheus.NewRegistry()
	promReg.MustRegister(collectors.NewGoCollector(), collectors.NewProcessCollector(collectors.ProcessCollectorOpts{}))
	m := metrics.New(promReg)

	store, err := jobs.Open(signals, cfg.DatabaseURL, cfg, m, log)
	if err != nil {
		return fmt.Errorf("database: %w", err)
	}
	defer store.Close()
	workers := registry.New(cfg.Leases, m)
	sched := scheduler.New(cfg, store, workers.LiveWorkers, m, log)

	// Background loops outlive the signal: in-flight requests need them while draining.
	work, stopWork := context.WithCancel(context.Background())
	var wg sync.WaitGroup
	defer wg.Wait()
	defer stopWork()
	wg.Go(func() { store.Run(work) })
	wg.Go(func() { sched.Run(work) })
	wg.Go(func() { workers.Run(work, func(id string) { sched.ReleaseWorker(work, id) }) })

	handler := api.New(cfg, sched, store, workers, m, promReg, store.Ping, log)
	// No WriteTimeout: it would cut off long polls and slow inferences.
	srv := &http.Server{
		Addr:              cfg.Listen,
		Handler:           handler,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       time.Minute,
		IdleTimeout:       2 * time.Minute,
		ErrorLog:          slog.NewLogLogger(log.Handler(), slog.LevelWarn),
	}
	served := make(chan error, 1)
	go func() { served <- srv.ListenAndServe() }()
	log.Info("listening", "addr", cfg.Listen)

	select {
	case err := <-served:
		return err
	case <-signals.Done():
	}
	stopSignals() // a second signal kills the process
	log.Info("shutting down")

	drain, cancel := context.WithTimeout(context.Background(), drainTimeout)
	defer cancel()
	if d, ok := handler.(interface{ Drain(context.Context) }); ok {
		d.Drain(drain)
	}
	// Anything still waiting after the drain is answered by the stopping scheduler.
	stopWork()
	closing, cancelClosing := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancelClosing()
	if err := srv.Shutdown(closing); err != nil {
		return fmt.Errorf("shutdown: %w", err)
	}
	return nil
}
