"""Shared cosine retrieval evaluation for validation and held-out testing."""
from .metrics import mean_recall, retrieval_metrics


def cosine_scores(text, image):
    import torch.nn.functional as F
    return F.normalize(text, dim=-1) @ F.normalize(image, dim=-1).t()


def evaluate_model(model, records, image_root, batch_size=32):
    import torch
    from torch.utils.data import DataLoader
    from .dataset import RemoteCaptionDataset, collate_batch, unique_image_records
    from .vision import build_image_transform
    if not records:
        raise ValueError("Evaluation split is empty")
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    image_records = unique_image_records(records)
    loader = DataLoader(RemoteCaptionDataset(image_records, image_root, build_image_transform(train=False)),
                        batch_size=batch_size, collate_fn=collate_batch)
    try:
        with torch.no_grad():
            images = torch.cat([model.encode_image(batch["images"].to(device))[0].cpu() for batch in loader])
            texts = torch.cat([model.encode_text([r.caption_zh for r in records[start:start + batch_size]])[0].cpu()
                               for start in range(0, len(records), batch_size)])
        index = {r.image_id: i for i, r in enumerate(image_records)}
        scores = cosine_scores(texts, images)
        text_relevance = [[index[r.image_id]] for r in records]
        image_relevance = [[] for _ in image_records]
        for i, record in enumerate(records):
            image_relevance[index[record.image_id]].append(i)
        t2i = retrieval_metrics(scores, text_relevance)
        i2t = retrieval_metrics(scores.t(), image_relevance)
        return {"T2I": t2i, "I2T": i2t, "T2I-mR": mean_recall(t2i), "I2T-mR": mean_recall(i2t), "mR": mean_recall(t2i, i2t),
                "images": len(image_records), "captions": len(records), "similarity": "cosine"}
    finally:
        model.train(was_training)
