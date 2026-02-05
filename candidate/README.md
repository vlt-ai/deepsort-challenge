# Candidate Instructions

Welcome to the DeepSORT tracking challenge! Your task is to implement a person tracking service that maintains consistent identities across multiple cameras.

## The Challenge

You will receive a stream of detection events from multiple cameras. Each event contains:
- `event_id`: Unique identifier for this detection
- `timestamp_ms`: When the detection occurred
- `camera_id`: Which camera captured the detection
- `embedding`: A 512-dimensional vector representing the person's appearance
- `frame_number`: Frame number within the camera stream

Your goal is to assign a consistent `track_id` to each detection such that:
1. The same person gets the same track ID across all their appearances
2. Different people get different track IDs
3. Cross-camera appearances of the same person are correctly matched

## Getting Started

### 1. Install Dependencies

```bash
pip install -e ".[dev]"
```

### 2. Generate Proto Files

```bash
python -m framework.cli generate-proto
```

### 3. Understand the Interface

Look at `candidate/service.py`. The key class is `TrackingService` with the method:

```python
def process_detection(self, detection: Detection) -> TrackingResult:
    """Process a single detection and return a track assignment."""
```

### 4. Run Your Solution

```bash
# Terminal 1: Start the test harness
python -m framework.cli run --num-people 10 --fps 30

# Terminal 2: Run your client
python -m candidate.client
```

## Implementation Tips

### Embedding Similarity

Embeddings are unit vectors. Use cosine similarity to compare them:

```python
similarity = np.dot(embedding1, embedding2)  # Range: [-1, 1]
```

A similarity above 0.7 typically indicates the same person.

### Track Management

Consider:
- How to store embeddings for known tracks
- When to create new tracks vs. match existing ones
- How to handle appearance changes over time
- How to optimize for both accuracy and speed

### Example Strategy

1. Maintain a dictionary of tracks with their recent embeddings
2. For each new detection, compute similarity to all tracks
3. If best match exceeds threshold, assign to that track
4. Otherwise, create a new track
5. Periodically update track embeddings

## Evaluation Criteria

Your solution will be evaluated on:

| Metric | Description | Target |
|--------|-------------|--------|
| MOTA | Multi-Object Tracking Accuracy | > 0.8 |
| ID Switches | Track ID changes for same person | < 5% |
| Throughput | Events per second | > 100 evt/s |
| P99 Latency | 99th percentile processing time | < 10ms |

## Testing Locally

```bash
# Quick test
python -m framework.cli run --num-people 5 --fps 10 --duration 10

# Full evaluation
python -m framework.cli run --num-people 50 --fps 30 --duration 60 --output results.json

# Validate submission
python -m framework.cli validate
```

## Submission

1. Implement your solution in `candidate/service.py`
2. Ensure `python -m framework.cli validate` passes
3. Share your repository URL with the evaluator

Good luck!
