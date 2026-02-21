# Waste Classification Using Transfer Learning

This project develops an automated image classification system for sorting common waste types. It compares a traditional computer vision pipeline (HOG + SVM) with a modern deep learning approach based on transfer learning (MobileNetV3).

The main goals are:
- Quantify the performance difference between handcrafted features and learned representations
- Evaluate the impact of progressive fine-tuning, data augmentation, class balancing, and regularization
- Produce a lightweight, high-accuracy model suitable for real-world waste sorting applications

## Dataset

Multi-class waste images covering the following categories:

- Plastic
- Paper
- Cardboard
- Clothes
- Shoes
- Biological (organic) waste
- Trash / mixed residual waste

Preprocessing:
- Images resized to 224×224 (deep learning) or 128×128 (baseline)
- Standard train / validation / test split
- Class imbalance addressed using class-weighted cross-entropy loss

## Baseline Model – HOG + SVM

Pipeline:
1. Convert image to grayscale
2. Resize to 128×128 pixels
3. Extract Histogram of Oriented Gradients (HOG) features
4. Train linear SVM classifier with balanced class weights

**Result**  
Test accuracy: ≈ 52%

**Limitation**  
HOG primarily captures edge and gradient orientation information, making it difficult to distinguish classes with similar textures but different semantic content (e.g., plastic vs. clothes, paper vs. cardboard).

## Main Model – MobileNetV3 Transfer Learning

**Architecture**  
- Backbone: MobileNetV3-Large pretrained on ImageNet  
- Input: 224×224×3  
- Custom classification head: Global Average Pooling → Dropout → Dense (softmax)

Training proceeded in three progressive stages:

### Stage 1 – Feature Extraction (frozen backbone)
- Backbone weights frozen  
- Optimizer: AdamW (lr = 1e-3)  
- Dropout: 0.4  
- Strong data augmentation (random flips, rotations, brightness/contrast adjustments, etc.)  
- Class-weighted loss  

→ Validation accuracy ≈ 85%

### Stage 2 – Fine-tuning last 30 layers
- Unfreeze last 30 layers  
- Optimizer: AdamW (lr = 5e-5) with learning rate scheduling  
- Continue augmentation and class weighting  

→ Validation accuracy ≈ 86.14%  
→ Test accuracy ≈ 89.11%  
→ Top-3 accuracy ≈ 97.39%

### Stage 3 – Fine-tuning last 60 layers (final model)
- Unfreeze last 60 layers  
- Same optimizer and hyperparameters as Stage 2  

→ Validation accuracy ≈ 89.08%  
→ **Test accuracy ≈ 90.45%**  
→ **Top-3 accuracy ≈ 98.06%**

## Ablation Study

Controlled experiments isolating individual design choices:

| Configuration                        | Test Accuracy | Δ vs. Final Model | Key Insight                                  |
|--------------------------------------|---------------|-------------------|----------------------------------------------|
| No data augmentation                 | 86.20%        | −4.25%            | Augmentation is the most important factor for generalization |
| No class weights                     | 86.58%        | −3.87%            | Class balancing noticeably helps minority classes |
| Dropout 0.2 (instead of 0.4)         | 87.02%        | −3.43%            | Higher dropout better prevents mild overfitting |
| Fine-tune only last 30 layers        | 89.11%        | −1.34%            | Deeper fine-tuning consistently improves performance |
| **Final model (fine-tune 60 layers)**| **90.45%**    | —                 | Best overall performance                     |

## Evaluation Metrics

- Primary: Test set accuracy  
- Secondary: Macro F1-score, Top-3 accuracy  
- Diagnostics: Normalized confusion matrix, per-class Precision-Recall curves, one-vs-rest ROC curves

## Key Findings

- Transfer learning with MobileNetV3 outperforms the classical baseline by a large margin (90.45% vs 52%)  
- Progressive unfreezing of deeper layers consistently improves domain adaptation  
- Data augmentation provides the single largest gain in generalization  
- Class weighting remains beneficial even with strong augmentation  
- The final model achieves >90% accuracy and near 98% top-3 reliability while remaining lightweight

## Conclusion

The fine-tuned MobileNetV3 model delivers excellent classification performance for waste sorting tasks, with strong generalization and efficiency suitable for deployment in smart bins, conveyor sorting systems, or mobile recycling applications.

The substantial performance gap relative to the HOG+SVM baseline underscores the superiority of learned hierarchical features over handcrafted descriptors for visually challenging multi-class problems like waste classification.

