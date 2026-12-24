# Benchmarks

Load tests and fault injection for Relay on one machine. Every number in a report comes from
`results/<experiment>.json`, and every request behind it from `results/raw/<experiment>.jsonl.gz`.

## Running

The images must exist: `docker build -t relay-control-plane:dev control-plane` and `docker build -t
relay-worker:dev worker`. The runner needs Python 3.11 with `httpx`, `numpy`, `matplotlib`,
`psutil`, `psycopg[binary]` and `pyyaml`.

```sh
# Once. Builds data/scifact.json from the Hugging Face cache; needs pyarrow and huggingface_hub.
python benchmarks/workload.py

python benchmarks/run.py all             # everything
python benchmarks/run.py scheduling      # or any other experiment listed below
python benchmarks/run.py report          # results/tables.md and results/*.png
python benchmarks/run.py --quick all     # smoke test, not for quoting
```

`all` is planned to take about 45 minutes on an idle machine. It needs about 4 GB of memory in the
Docker VM for the four workers of the scaling experiment. It does not include `autoscaling.py`,
which runs on the Kind cluster:

```sh
make kind-up SCALING=queue-autoscaling   # or cpu-autoscaling
python benchmarks/autoscaling.py queue-autoscaling --worker-rate 25 --high 2
```

`--worker-rate` is the number of mixed texts one worker handles per second, and `--high` the high load in
units of it. Each combination was run once.

To repeat the overload comparison, build the control plane from before the change and name it:

```sh
mkdir -p /tmp/before && git archive 598f3aa~1 control-plane | tar -x -C /tmp/before
docker build -t relay-control-plane:before-overload-fix /tmp/before/control-plane
python benchmarks/run.py --before-image relay-control-plane:before-overload-fix overload
```

A run refuses to start when the host CPU is more than 20% busy, when less than 1.5 GB of memory is
available, or on battery. `--force` overrides that. Results from `--quick` or from a machine that
failed the check are marked provisional, in the JSON, the tables and the charts.

The stack is a compose project of its own, `relay-bench`, with its own network, volume, free ports
and secrets generated for the run. It is removed at the end of each experiment. If a `relay-bench`
stack is already there, the runner stops instead of removing it.

## Method

**Repetitions.** The batching modes, policies and worker counts run three times; the sweeps, the
default batching settings, the scheduling settings beside the policies, `overhead`, `overload` and
`runtimes` run twice. The JSON holds every run. Each repetition is a block that contains all
variants once, in a new random order, so slow drift such as heating affects them alike. Within a
repetition all variants get the same arrival times and texts. Tables show the median and, in
parentheses, the lowest and highest of the repetitions. Three repetitions show gross noise; they are
not enough for a confidence interval.

**Fresh state.** Workers stay up during an experiment. For every run the control plane is replaced
and starts on a new, empty database.

**Open loop.** Latency is measured with Poisson arrivals drawn in advance. A request is sent when it
is due, whatever happened to earlier ones, and its latency counts from the time it was *due*. A slow
server therefore cannot reduce the load it is measured with, and delays in the generator show up as
latency. The difference between due and sent is recorded as send lag.

**Failures.** Timeouts, rejections and errors stay in the sample. For percentiles they rank as
slower than every answered request; a percentile that falls on one is reported as *failed*.
Percentiles over the answered requests alone would make a policy look better the more requests it
drops. They are in the JSON as `latency_ms_successful_only`. Percentiles are nearest-rank on raw
samples, not taken from histograms. Goodput counts requests answered within the stated limit.

**Saturation.** Throughput is measured with 128 requests always outstanding, four full batches. No
latency is reported from these phases. When the window ends the generator hangs up. Rates are
counted from the end of the first batch in the window to the last one, because a batch of long texts
takes a noticeable part of the window.

**Generator.** `loadgen.py` runs in a container next to the control plane. On the Windows host it
would measure the Docker Desktop port proxy and 15 ms timers as well. It uses a small HTTP client on
asyncio streams. The `overhead` experiment runs it against a server that answers immediately and
reports the latency and lag that come from the generator itself.

**Workload.** SciFact: its 1,109 queries (median about 23 tokens) as short texts, its 5,183 titles
with abstracts as long ones. Three quarters of the abstracts are longer than the 256 tokens MiniLM
reads and are truncated, so long texts are almost uniform in length. The mixed set alternates
between the two.

### Experiments

| Name | Workers | What is compared |
|---|---|---|
| `overhead` | 0 | the generator alone at 250 to 2,000 requests/s |
| `batching` | 1 | no batching, batching modes, and sweeps of size and wait |
| `scheduling` | 2 | policies, background batch cap and reserved worker under one mixed load |
| `overload` | 1 | offered load at 0.5, 1, 2 and 4 times the capacity |
| `scaling` | 1, 2, 4 | background throughput with identical workers |
| `faults` | 2 | workers and the control plane killed during a job |
| `runtimes` | 1 | `RELAY_RUNTIME` torch, onnx, onnx-int8 |

*Batching.* Relay has no fixed-size mode. It is emulated with `max_wait_ms: 4000`, so a batch leaves
only when it is full while requests keep coming. A real fixed-size batcher would never send the last
partial batch. Arrivals continue for two seconds after the window to keep that tail out of the
figures; if 32 requests take longer than that to arrive, part of the tail is still in them. With a
full queue, fixed and dynamic batching do the same thing, and their saturated throughput should
agree. Offered rates are 60% of the capacity without batching, and 60% of the capacity with it. If
batching helps enough, the second one overloads the variant without batching; that is the intention,
and it shows as timeouts and rejections.

`max_batch_tokens` is 0 in this experiment, because the default of 4096 would cut batches of long
texts to 16 and the variants would no longer be what their names say. One variant has the shipped
defaults, cap included. All other experiments use the default cap. The scheduler also makes a batch
smaller when its members would miss their deadlines. The runner therefore checks the mean batch size
of the saturated phases, and of all phases with a fixed size, and the tables say so if batches were
not full.

*Overload.* Mixed texts with a timeout of 5 seconds, at multiples of the saturated throughput on the
same mix. Half of the texts are short and half long, and the share that is answered is given for
each. A scheduler can raise its count of answers by giving up the long texts, so goodput above
capacity means that this happened and not that more work was done. *Dropped before running* and *run
for nothing* come from the control plane's counters and cover the whole run. The window starts four
seconds after the load does, so the first requests that waited for their full timeout end inside it,
and the figures are those of an overload that has just begun, not of a long one. The older control
plane gets the same arrivals and the same settings except `max_batch_tokens`, which it does not
know.

*Scheduling.* Capacity is measured first. All variants then get the same load: short texts at half
the interactive capacity, a burst of 100 at the middle of the window, and a job worth 1.3 windows of
background capacity that is submitted before the first request. Under `fifo` that job is older than
every request. The request timeout equals the latency limit, because the `deadline` policy schedules
against the timeout. Background throughput is counted in the same window, by commit time; completion
time covers the whole job. The suite sets `background_max_tokens` to 4096, the default when the
published results were made; the current default of 1024 is one of the variants.

*Scaling.* The job is larger than the window, so there is no tail in which workers run out of work.
The loss against perfect scaling has two parts. *Time spent computing* is the share of time workers
spend on batches; the rest is claiming, reporting and waiting, which is the cost of coordination.
*Speed while computing* falls when workers slow each other down through shared cores, memory
bandwidth and power, which is not Relay's doing.

*Faults.* The job is 45 seconds of measured capacity, all long texts. A worker is killed with
SIGKILL while it holds a batch, and its container starts again as a new worker. The control plane is
killed the same way and started two seconds later. Times are taken from the database clock.
Afterwards SQL checks that every item has exactly one result and that the job counters agree; a
trigger on `results` records every write, because the primary key would hide a result that was
replaced. The API must return every item, and the embeddings are compared with those of the
undisturbed run. The comparison with the neighbouring item shows what a mix-up would look like.
Batches differ between runs, so embeddings may differ by rounding; the check asks for a cosine above
0.99999 and the report gives the largest difference.

These checks support the guarantee in `docs/reliability.md`: items may run more than once, and at
most one result is committed. They do not show exactly-once execution, and a handful of kills is a
test, not a proof.

*Runtimes.* One worker per runtime is started on the same vCPU, and all but one are paused. The
runner checks the runtime each worker registers with. Embeddings are compared with those of the
first runtime.

## Limits

- Everything shares one laptop: generator, control plane, PostgreSQL and workers. Workers are pinned
  to one vCPU each (4 to 7) and the rest to vCPUs 0 to 3, so inside the VM they do not compete for a
  vCPU.
- The Core Ultra 7 256V has four performance and four low-power cores, and Windows decides which one
  runs a vCPU. Workers are not equal, and pinning inside the VM cannot change that. Four workers
  plus the rest cannot all be on performance cores, so scaling to four measures this machine as much
  as Relay.
- Power and temperature limits lower the clock under sustained load. Random order spreads that over
  the variants but does not remove it.
- Client and server are on one machine, so there is no network latency.
- PostgreSQL runs with its defaults, `fsync` on, on the virtual disk of the Docker VM.
- One model, on CPU, one thread per worker. Batching gains on a GPU would be different.
- A background batch is not preempted and takes seconds on this CPU, so a window holds few of them.
  Background figures move in steps of a batch.
- Capacity is measured at the start of an experiment. If the machine slows down later, the same
  offered rate is a higher load.

## Data

The texts are from SciFact (Wadden et al., 2020, "Fact or Fiction: Verifying Scientific Claims") as
packaged by BEIR, [`BeIR/scifact`](https://huggingface.co/datasets/BeIR/scifact) at revision
`b3b5335`. Its dataset card says CC BY-SA 4.0; the abstracts come from the Semantic Scholar corpus
and carry their own terms. The texts are not part of this repository: `data/` is ignored by git, and
the raw results contain positions in the dataset, not text.
