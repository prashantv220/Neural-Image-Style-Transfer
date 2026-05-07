# Neural-Image-Style-Transfer
Uses a pretrained VGG-19 to separate content and style of two input images and blend them into a single output. Style is captured via Gram matrices across 5 conv layers, content at conv4_2, with Total Variation loss added for smoothness. Optimized using L-BFGS.
