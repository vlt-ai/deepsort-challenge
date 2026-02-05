# DeepSORT Interview Challenge

A framework for evaluating backend engineers on real-time multi-camera person tracking using embedding comparison.

## Overview

This challenge simulates a multi-camera surveillance system where people move between cameras. Your task is to implement a tracking service that maintains consistent identity (track IDs) for the same person across different cameras and over time.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Test Harness (Framework)                    │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │   Stream     │    │    gRPC      │    │    Evaluator     │  │
│  │  Generator   │───▶│   Server     │───▶│  (Metrics/JSON)  │  │
│  └──────────────┘    └──────────────┘    └──────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼ gRPC Bidirectional Stream
┌─────────────────────────────────────────────────────────────────┐
│                    Candidate Solution                            │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │   Embedding  │    │   Identity   │    │    Tracking      │  │
│  │   Matching   │───▶│    Store     │───▶│    Service       │  │
│  └──────────────┘    └──────────────┘    └──────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Installation

```bash
# Clone and install dependencies
pip install -e ".[dev]"

# Generate protobuf files
python -m framework.cli generate-proto
```

### Running the Challenge

```bash
# Terminal 1: Start the test harness
python -m framework.cli run --num-people 10 --fps 30 --duration 30

# Terminal 2: Run your solution
python -m candidate.client
```

### CLI Commands

```bash
# Run with custom parameters
python -m framework.cli run \
  --num-people 50 \
  --fps 30 \
  --num-cameras 4 \
  --duration 60

# Stress test with ramping parameters
python -m framework.cli stress \
  --ramp-people 10,50,100 \
  --ramp-fps 10,30,60

# Generate JSON report
python -m framework.cli run --output results.json

# Validate submission structure
python -m framework.cli validate

# Evaluate a submission
python -m framework.cli evaluate ./path/to/submission
```

## Project Structure

```
interviews/
├── proto/
│   └── tracking.proto        # gRPC service definitions
├── framework/                 # Test harness (provided)
│   ├── cli.py                # CLI entry point
│   ├── config.py             # Configuration
│   ├── generator/            # Synthetic data generation
│   ├── server/               # gRPC streaming server
│   └── evaluator/            # Metrics and reporting
├── candidate/                 # Your implementation goes here
│   ├── service.py            # Tracking service (implement this)
│   ├── client.py             # gRPC client (provided)
│   └── README.md             # Candidate instructions
└── tests/                    # Framework tests
```

## Evaluation Metrics

Your solution will be evaluated on:

- **Throughput**: Events processed per second
- **Latency**: P50, P95, P99 processing time
- **Accuracy**:
  - MOTA (Multi-Object Tracking Accuracy)
  - ID switches (lower is better)
  - Precision and recall

## Submission

1. Fork this repository
2. Make your fork private
3. Implement your solution in `candidate/service.py`
4. Test locally: `python -m framework.cli run`
5. Share your private repo URL with the evaluator

## License

MIT
