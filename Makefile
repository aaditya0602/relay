# Targets need GNU make and a POSIX shell (Git Bash on Windows).
COMPOSE ?= docker compose
PYTHON ?= python
WORKERS ?= 2
# base, cpu-autoscaling or queue-autoscaling
SCALING ?= base
# A kubeconfig of its own, so creating the cluster never changes your current context.
KUBECONFIG_FILE ?= $(HOME)/.kube/kind-relay.config
KUBECTL = kubectl --kubeconfig "$(KUBECONFIG_FILE)" --context kind-relay
KEDA_VERSION ?= 2.21.2
METRICS_SERVER_VERSION ?= 0.9.2
OVERLAY = $(if $(filter base,$(SCALING)),deployments/kubernetes/base,deployments/kubernetes/overlays/$(SCALING))

.PHONY: up down test integration lint kind-up kind-down

up:
	OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318 $(COMPOSE) --profile monitoring up -d --build --scale worker=$(WORKERS)

down:
	$(COMPOSE) --profile monitoring down

# Database tests run only when RELAY_TEST_DATABASE_URL is set.
test:
	cd control-plane && go test ./...
	$(PYTHON) -m pytest worker tests/correctness

# Against the running stack, using the keys in .env.
integration:
	set -a; . ./.env; set +a; \
	RELAY_URL=http://127.0.0.1:$${RELAY_PORT:-8080} $(PYTHON) -m pytest tests/integration

lint:
	cd control-plane && test -z "$$(gofmt -l .)" && go vet ./...
	$(PYTHON) -m ruff check --config worker/ruff.toml worker tests

kind-up:
	test -f .env
	kind get clusters | grep -qx relay || kind create cluster --config deployments/kubernetes/kind-config.yaml --kubeconfig "$(KUBECONFIG_FILE)"
	kind export kubeconfig --name relay --kubeconfig "$(KUBECONFIG_FILE)"
	docker build -t relay-control-plane:dev control-plane
	docker build -t relay-worker:dev worker
	kind load docker-image relay-control-plane:dev relay-worker:dev --name relay
# Only one autoscaler may own the workers, so switching removes the other one.
ifeq ($(SCALING),cpu-autoscaling)
	$(KUBECTL) apply -f https://github.com/kubernetes-sigs/metrics-server/releases/download/v$(METRICS_SERVER_VERSION)/components.yaml
# kind kubelets use self-signed certificates.
	$(KUBECTL) -n kube-system patch deployment metrics-server --type=json -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
	-$(KUBECTL) -n relay delete scaledobject worker --ignore-not-found
endif
ifeq ($(SCALING),queue-autoscaling)
	$(KUBECTL) apply --server-side -f https://github.com/kedacore/keda/releases/download/v$(KEDA_VERSION)/keda-$(KEDA_VERSION).yaml
	$(KUBECTL) -n keda rollout status deployment/keda-operator --timeout=180s
	-$(KUBECTL) -n relay delete hpa worker --ignore-not-found
endif
	$(KUBECTL) apply -f deployments/kubernetes/base/namespace.yaml
	$(KUBECTL) -n relay create secret generic relay-secrets --from-env-file=.env --dry-run=client -o yaml | $(KUBECTL) apply -f -
	$(KUBECTL) apply -k $(OVERLAY)
# The image tags do not change, so restart to pick up a rebuild.
	$(KUBECTL) -n relay rollout restart deployment/control-plane deployment/worker
	$(KUBECTL) -n relay rollout status deployment/control-plane --timeout=300s
	$(KUBECTL) -n relay rollout status deployment/worker --timeout=300s

kind-down:
	kind delete cluster --name relay --kubeconfig "$(KUBECONFIG_FILE)"
