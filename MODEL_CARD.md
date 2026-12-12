# Model card — SmallCNN for FashionMNIST

## Model details

I trained `SmallCNN` in PyTorch to classify 28 × 28 grayscale images. It has two 3 × 3 convolutional layers with 32 and 64 filters, each followed by batch normalization, ReLU, and max pooling. The classifier uses a 256-unit hidden layer, 30% dropout, and 10 output scores. I trained it on CUDA for 10 epochs using Adam, cross-entropy loss, a learning rate of 0.001, a batch size of 64, and a random seed of 0.

## Intended use

Students and developers can use this model to classify a single FashionMNIST-style clothing item, investigate prediction errors, and compare CPU and GPU inference speed. Its intended use is experimentation with these ten categories. Automatically labeling real sellers’ product photos is outside its tested scope.

## Training data

I used a balanced FashionMNIST subset with 5,000 training images from the official training split and 1,000 validation images from the official test split. Each class had 500 training and 100 validation examples. The ten classes were T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, and Ankle boot. I used 28 × 28 grayscale tensors with pixel values scaled to [0, 1], shuffled the training images, and used no data augmentation.

## Evaluation results (Module 1)

My best validation accuracy was **88.3% at epoch 9**. The saved checkpoint was from epoch 10, when validation accuracy was **87.9%** and training accuracy was **94.0%**. Training loss decreased every epoch, from 0.7580 to 0.1669. Validation loss started at 0.4999, reached its lowest value of 0.3355 at epoch 5, and then fluctuated before finishing at 0.3645. The final 6.1 percentage-point accuracy gap suggests some overfitting.

## Inference performance (Module 2)

I benchmarked a one-epoch stand-in with the same `SmallCNN` architecture. It runs the same forward-pass operations at each batch size, making it suitable for measuring inference speed. I used evaluation mode, disabled gradients, and created inputs on each device before timing. I averaged 20 forward passes after three warmups and synchronized CUDA before starting and stopping each timer.

| Batch size | CPU latency (ms/batch) | GPU latency (ms/batch) | CPU throughput (images/s) | T4 GPU throughput (images/s) |
|---:|---:|---:|---:|---:|
| 1 | 0.611 | 0.380 | 1,636.2 | 2,629.6 |
| 16 | 2.499 | 0.395 | 6,402.0 | 40,528.5 |
| 64 | 7.124 | 0.548 | 8,983.4 | 116,854.8 |
| 256 | 37.193 | 1.951 | 6,882.9 | 131,216.5 |

The T4’s throughput advantage grew from **1.6× at batch 1** to **19.1× at batch 256**. These measurements cover one benchmark run and exclude image preparation and transfer time.

## Limitations and failure modes

The saved model misclassified **121 of 1,000 validation images**. I did not measure per-class accuracy, so I can’t say which category caused the most errors. I would check Shirt versus T-shirt/top first because their outlines can look similar at this resolution. The model also has no “unknown” class, so even a hat would receive one of the ten supported labels. I did not evaluate on real product photos or a separate, untouched test set.

## Ethical considerations

An incorrect catalog label could make a seller’s item harder to find or show shoppers an unrelated product. Before anyone relied on these predictions, I would evaluate real product photos used with permission, check precision and recall for each category, and inspect mistakes across different backgrounds and lighting conditions. I would also let sellers review and correct suggested labels before publication.

## Portfolio Note

With my embedded software background, I especially enjoyed figuring out what the GPU timer was actually measuring. The T4 processed 16 images in 0.395 ms, barely longer than one image, which made the value of batching click for me. Next time, I’d save the best checkpoint and inspect which clothing categories it confuses. I’d like to bring that same debugging approach to deep learning roles where accuracy and inference speed both matter.
