package scheduler

import (
	"testing"
	"testing/synctest"
	"time"

	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/aaditya0602/relay/control-plane/internal/core"
)

func TestSpans(t *testing.T) {
	spans := tracetest.NewSpanRecorder()
	previous := otel.GetTracerProvider()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spans)))
	defer otel.SetTracerProvider(previous)

	synctest.Test(t, func(t *testing.T) {
		e := start(t, nil)
		const first, second = "0af7651916cd43dd8448eb211c80319c", "4bf92f3577b34da6a3ce929d0e0e4736"
		for i, trace := range []string{first, second, ""} {
			item := core.Item{ID: string(rune('a' + i)), Model: model, EstTokens: 5, Arrived: time.Now(), Deadline: time.Now().Add(time.Second)}
			if trace != "" {
				item.TraceParent = "00-" + trace + "-b7ad6b7169203331-01"
			}
			if _, err := e.s.Submit(item); err != nil {
				t.Fatal(err)
			}
		}
		b := e.claim("w")
		time.Sleep(5 * ms)
		e.complete(report(b))

		ended := spans.Ended()
		if len(ended) != 3 {
			t.Fatalf("%d spans, want two queue spans and a batch span", len(ended))
		}
		for i, trace := range []string{first, second} {
			s := ended[i]
			if s.Name() != "queue" || s.SpanContext().TraceID().String() != trace || s.EndTime().Sub(s.StartTime()) != 10*ms {
				t.Errorf("queue span %s in %s for %v", s.Name(), s.SpanContext().TraceID(), s.EndTime().Sub(s.StartTime()))
			}
		}
		s := ended[2]
		if s.Name() != "batch" || s.SpanContext().TraceID().String() != first || s.EndTime().Sub(s.StartTime()) != 5*ms {
			t.Errorf("batch span %s in %s", s.Name(), s.SpanContext().TraceID())
		}
		if len(s.Links()) != 1 || s.Links()[0].SpanContext.TraceID().String() != second {
			t.Errorf("links %v", s.Links())
		}
		if want := "00-" + first + "-" + s.SpanContext().SpanID().String() + "-01"; b.TraceParent != want {
			t.Errorf("worker continues %s, want %s", b.TraceParent, want)
		}
	})
}
