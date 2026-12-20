# System architecture

## Offline processing

    Instructor-provided synthetic generator
                     |
    Cleaning, audit and fixed stratified partitions
                     |
    Training-only statistics and feature construction
                     |
    ETA pipeline | Cancellation pipeline | Neural challenger
                     |
    Frozen model artifacts and decision threshold

Customer segmentation, anomaly investigation and item-based
recommendation consume the verified analytical datasets.

## Online processing

    Validated FastAPI request
               |
    Saved build_features transformer
               |
    Frozen training frequencies and fitted preprocessing
               |
    ETA or cancellation estimator
               |
    Prediction validation and human-oversight band
               |
    Response and privacy-minimised numerical log

## Support

    Customer question
           |
    Input and content checks
           |
    Cosine, BM25, fusion and re-ranking
           |
    Similarity and learned answerability decisions
           |
    Grounded generation or policy-text fallback
           |
    Output sanitisation and source attribution

## Operational controls

Data, model and output gates protect release acceptance.
Process-local monitoring records prediction volume, errors,
rolling cancellation flags and latency percentiles.
Raw input distributions and city-level outcomes support
distribution and responsible-AI evaluation.

The academic system is not an externally deployed production service.
