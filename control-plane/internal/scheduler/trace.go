package scheduler

import (
	"context"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"

	"github.com/aaditya0602/relay/control-plane/internal/core"
)

const tracerName = "relay/scheduler"

var noSpan = trace.SpanFromContext(context.Background())

func remoteContext(traceparent string) context.Context {
	if traceparent == "" {
		return context.Background()
	}
	return propagation.TraceContext{}.Extract(context.Background(), propagation.MapCarrier{"traceparent": traceparent})
}

// startBatchSpan makes the batch a child of its first item's request, linked to
// the others, and sets b.TraceParent for the worker to continue.
func startBatchSpan(b *core.Batch, policy string, estTokens int) trace.Span {
	ctx := remoteContext(b.Items[0].TraceParent)
	var links []trace.Link
	for _, it := range b.Items[1:] {
		if sc := trace.SpanContextFromContext(remoteContext(it.TraceParent)); sc.IsValid() {
			links = append(links, trace.Link{SpanContext: sc})
		}
	}
	ctx, span := otel.Tracer(tracerName).Start(ctx, "batch", trace.WithTimestamp(b.ClaimedAt), trace.WithLinks(links...),
		trace.WithAttributes(
			attribute.String("relay.model", b.Model),
			attribute.String("relay.class", b.Class.String()),
			attribute.String("relay.policy", policy),
			attribute.Int("relay.batch_size", len(b.Items)),
			attribute.Int("relay.est_tokens", estTokens),
		))
	carrier := propagation.MapCarrier{}
	propagation.TraceContext{}.Inject(ctx, carrier)
	b.TraceParent = carrier["traceparent"]
	return span
}

func endBatchSpan(span trace.Span, failure string) {
	if failure != "" {
		span.SetStatus(codes.Error, failure)
	}
	span.End()
}

// traceQueueWait records how long each traced item waited.
func traceQueueWait(b *core.Batch) {
	for _, it := range b.Items {
		if it.TraceParent == "" {
			continue
		}
		_, span := otel.Tracer(tracerName).Start(remoteContext(it.TraceParent), "queue", trace.WithTimestamp(it.Arrived),
			trace.WithAttributes(
				attribute.String("relay.model", b.Model),
				attribute.String("relay.class", b.Class.String()),
				attribute.Int("relay.attempt", it.Attempts),
			))
		span.End(trace.WithTimestamp(b.ClaimedAt))
	}
}
