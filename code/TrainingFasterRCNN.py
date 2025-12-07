import os
import json
from PIL import Image
import torch
import torch.utils.data
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.ops import box_iou


# Custom COCO Dataset
class COCODataset(torch.utils.data.Dataset):
    def __init__(self, images_dir, ann_file, transforms=None):
        self.images_dir = images_dir
        self.transforms = transforms

        with open(ann_file, "r") as f:
            data = json.load(f)

        # COCO format
        self.images = data["images"]
        self.annotations = data["annotations"]

        # Map image_id → list of annotations
        self.ann_map = {}
        for ann in self.annotations:
            img_id = ann["image_id"]
            if img_id not in self.ann_map:
                self.ann_map[img_id] = []
            self.ann_map[img_id].append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_id = img_info["id"]
        file_name = img_info["file_name"]

        img_path = os.path.join(self.images_dir, file_name)

        # Loading image
        try:
            img = Image.open(img_path).convert("RGB")
        except:
            # Skipping unreadable files
            return None

        # Getting annotations for this image
        anns = self.ann_map.get(img_id, [])

        # Avoiding empty targets
        if len(anns) == 0:
            return None 

        boxes = []
        labels = []

        for ann in anns:
            xmin, ymin, w, h = ann["bbox"]
            xmax = xmin + w
            ymax = ymin + h

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(ann["category_id"])

        # Convert to tensors
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([img_id])
        }

        if self.transforms is not None:
            img = self.transforms(img)

        return img, target


# Collate Function to remove samples with no signs
def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return [], []
    images, targets = zip(*batch)
    return list(images), list(targets)


# Accuracy Function
def evaluate_accuracy(model, data_loader, device, iou_threshold=0.5):
    model.eval()
    correct = 0
    total_gt = 0

    with torch.no_grad():
        for images, targets in data_loader:
            if len(images) == 0:
                continue

            images = [img.to(device) for img in images]
            outputs = model(images)

            for output, target in zip(outputs, targets):
                gt_boxes = target["boxes"].to(device)
                gt_labels = target["labels"].to(device)

                pred_boxes = output["boxes"]
                pred_labels = output["labels"]
                pred_scores = output["scores"]

                # keep predictions above confidence threshold
                keep = pred_scores >= 0.5
                pred_boxes = pred_boxes[keep]
                pred_labels = pred_labels[keep]

                total_gt += len(gt_boxes)

                if len(pred_boxes) == 0:
                    continue

                ious = box_iou(pred_boxes, gt_boxes)

                for i in range(len(gt_boxes)):
                    max_iou, index = ious[:, i].max(0)

                    if max_iou > iou_threshold and pred_labels[index] == gt_labels[i]:
                        correct += 1

    accuracy = correct / total_gt if total_gt > 0 else 0
    print(f"\nValidation Accuracy (IoU > {iou_threshold}): {accuracy*100:.2f}%")
    return accuracy


# Train Faster R-CNN
def main():

    # Dataset path
    train_images = "dataset/fasterRNN_2/images/train"
    train_annotations = "dataset/fasterRNN_2/annotations/train_updatedcoco.json"

    val_images = "dataset/fasterRNN_2/images/valid"
    val_annotations = "dataset/fasterRNN_2/annotations/valid_updatedcoco.json"

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print("Using device:", device)

    transforms = T.Compose([T.ToTensor()])

    # Create datasets
    train_dataset = COCODataset(train_images, train_annotations, transforms)
    val_dataset = COCODataset(val_images, val_annotations, transforms)

    # DataLoaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collate_fn
    )

    # Model
    model = fasterrcnn_resnet50_fpn(pretrained=True)
    num_classes = 29
    model.roi_heads.box_predictor.cls_score.out_features = num_classes
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.SGD(params, lr=0.005,
                                momentum=0.9, weight_decay=0.0005)

    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                   step_size=3,
                                                   gamma=0.1)

    num_epochs = 20
    print("Starting training...")

    for epoch in range(num_epochs):
        model.train()

        for images, targets in train_loader:

            if len(images) == 0:
                continue  # skip empty batch

            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

        lr_scheduler.step()
        print(f"Epoch {epoch+1} completed, loss={losses.item():.4f}")

    print("Training complete!")

    # Save model
    torch.save(model.state_dict(), "faster_rcnn_trained.pth")
    print("Model saved → faster_rcnn_trained.pth")

    #Evaluating Accuracy
    evaluate_accuracy(model, val_loader, device)


if __name__ == "__main__":
    main()
