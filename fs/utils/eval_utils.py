import os
import clip
import torch
import os.path as osp
from sklearn.metrics import precision_score, recall_score, f1_score


def cls_acc(output, target, topk=1):
    pred = output.topk(topk, 1, True, True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    acc = correct[: topk].reshape(-1).float().sum().item()
    acc = 100 * acc / target.shape[0]
    return acc


def clip_classifier(classnames, template, clip_model):
    with torch.no_grad():
        clip_weights = []
        for classname in classnames:
            # Tokenize the prompts
            classname = classname.replace('_', ' ')
            texts = [t.format(classname) for t in template]
            texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            clip_weights.append(class_embedding)
        clip_weights = torch.stack(clip_weights, dim=1).cuda()
        
    return clip_weights


def pre_load_features(clip_model, loader):
    features, labels = [], []
    with torch.no_grad():
        for i, (images, target) in enumerate(loader):
            images, target = images.cuda(), target.cuda()
            image_features = clip_model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            features.append(image_features.to('cpu', non_blocking=True))
            labels.append(target.to('cpu', non_blocking=True))
        features, labels = torch.cat(features), torch.cat(labels)
    
    return features, labels


@torch.no_grad()
def zero_shot_eval(clip_model, dataset, loader, split="test"):
    assert split in ("train", "val", "test")
    # Textual features
    classnames = getattr(dataset, f"{split}_classnames") if split != "train" else dataset.classnames
    print("About to run clip_classifier", clip_model.visual.proj.device)
    textual_features = clip_classifier(classnames, dataset.template, clip_model)

    # Pre-load test features
    print("About to run pre_load_features", clip_model.visual.proj.device)
    test_features, test_labels = pre_load_features(clip_model, loader)
    test_features = test_features.cuda()
    test_labels = test_labels.cuda()
 
    # Zero-shot CLIP
    clip_logits = clip_model.logit_scale.exp() * test_features @ textual_features
    zs_acc = cls_acc(clip_logits, test_labels)
    print("\n**** Zero-shot CLIP's {} accuracy: {:.2f}. ****\n".format(split, zs_acc))

    # free-up memory
    del test_features, test_labels, textual_features
    torch.cuda.empty_cache()
    return zs_acc



@torch.no_grad()
def evaluate(clip_model, loader, template, classnames):
    clip_model.eval()
    texts = tokenize_texts(template, classnames)
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
        class_embeddings = clip_model.encode_text(texts)
    text_features = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)

    acc = 0.
    tot_samples = 0
    for i, (images, target) in enumerate(loader):
        images, target = images.cuda(), target.cuda()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            image_features = clip_model.encode_image(images)
        image_features = image_features/image_features.norm(dim=-1, keepdim=True)
        cosine_similarity = image_features @ text_features.t()
        acc += cls_acc(cosine_similarity, target) * len(cosine_similarity)
        tot_samples += len(cosine_similarity)
    
    acc /= tot_samples
    return acc


def compute_metrics(predictions, targets, num_classes, average='macro'):
    """
    Compute accuracy, precision, recall, and F1 score.

    Args:
        predictions: Tensor of predicted labels (N,)
        targets: Tensor of ground truth labels (N,)
        num_classes: Total number of classes
        average: 'macro' for all classes equally, 'micro' for global,
                 'weighted' for support-weighted

    Returns:
        dict with accuracy, precision, recall, f1
    """
    preds_np = predictions.cpu().numpy()
    targets_np = targets.cpu().numpy()

    # Accuracy
    accuracy = (preds_np == targets_np).mean() * 100

    # Precision, Recall, F1
    precision = precision_score(targets_np, preds_np, average=average, zero_division=0) * 100
    recall = recall_score(targets_np, preds_np, average=average, zero_division=0) * 100
    f1 = f1_score(targets_np, preds_np, average=average, zero_division=0) * 100

    return {
        'accuracy': accuracy,
        f'{average}_precision': precision,
        f'{average}_recall': recall,
        f'{average}_f1': f1
    }


@torch.no_grad()
def evaluate_with_metrics(clip_model, loader, template, classnames, device='cuda'):
    """
    Evaluate model and compute all metrics (Accuracy, Precision, Recall, F1).

    Args:
        clip_model: CLIP model
        loader: DataLoader
        template: Text template or list of prompts
        classnames: List of class names
        device: Device to run evaluation on

    Returns:
        dict with accuracy, precision, recall, f1
    """
    from utils.device import get_device_type_for_amp

    clip_model.eval()

    # Handle custom prompts (list) vs template (string with format)
    if isinstance(template, list):
        # Custom prompts (indexed list like DamageDataset)
        texts = clip.tokenize(template).to(device)
    else:
        # Standard template format
        texts = tokenize_texts(template, classnames, device=device)

    device_type = get_device_type_for_amp(device)

    with torch.amp.autocast(device_type=device_type, dtype=torch.float16):
        class_embeddings = clip_model.encode_text(texts)
    text_features = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)

    all_preds = []
    all_targets = []

    for images, target in loader:
        images = images.to(device)
        target = target.to(device)

        with torch.amp.autocast(device_type=device_type, dtype=torch.float16):
            image_features = clip_model.encode_image(images)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        logits = image_features @ text_features.t()
        preds = logits.argmax(dim=1)

        all_preds.append(preds)
        all_targets.append(target)

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    num_classes = len(classnames)
    metrics = compute_metrics(all_preds, all_targets, num_classes, average='macro')

    return metrics


def tokenize_texts(template, classnames, device='cuda'):
    # Handle both template string and list of prompts
    if isinstance(template, str):
        texts = [template.format(classname.replace('_', ' ')) for classname in classnames]
    elif isinstance(template, list):
        # Custom prompts (already formatted, one per class)
        texts = template
    else:
        raise ValueError(f"template must be str or list, got {type(template)}")

    tokenized_texts = clip.tokenize(texts)
    # Only move to device if it's not cuda (to avoid CUDA errors on Mac)
    if device != 'cuda':
        tokenized_texts = tokenized_texts.to(device)
    return tokenized_texts 


def dump(result: dict, args: dict, decimals: int = 4):
    import pandas as pd
    from typing import Iterable

    args["backbone"] = args["backbone"].replace("/", "-")
    
    outpath = osp.join(
        args["results_dir"], args["setting"], args["backbone"], args["dataset"], 
        f"shots_{args['shots']}", f"seed_{args['seed']}", args['mode'], 
        args["exp_name"]
    )
    if not outpath.endswith(".csv"): outpath += ".csv"
    os.makedirs(osp.dirname(outpath), exist_ok=True)

    result.update(args)
    result = {k: [v] for k, v in result.items()}
    df = pd.DataFrame.from_dict(result)

    for col in df.columns:
        if "acc" in str(col):
            df[col] = df[col].round(decimals)
    
    df.to_csv(outpath, index=False)
    print(f"Saved result at {outpath} =)")