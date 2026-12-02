# Vision and Recognition 2025–26

Two classification tasks for my final course project. I used neural networks to identify cats and dogs in photos and a support vector machine (SVM) to predict an employee’s experience level from salary and job information.
Cats and dogs
I evaluated a multilayer perceptron (MLP) and a small convolutional neural network (CNN) on the same 1,000 test images. I resized the images to 224 × 224 pixels and normalized them using the ImageNet mean and standard deviation. For the augmented MLP, I applied random flips, rotations, and changes in brightness and contrast to the training images.
Model	Test accuracy
Baseline MLP	58.7%
MLP with data augmentation	52.5%
CNN	69.9%


The CNN scored highest after 5 epochs. At 10 and 20 epochs, test accuracy fell and test loss rose, suggesting overfitting. In a separate 10-epoch MLP experiment, the best learning rate was 0.001 (59.0% accuracy), followed by 0.0001 (58.0%) and 0.01 (56.1%).
Employee experience level
I trained the SVM on the 2024 Salary Insights by Job Role dataset to predict four experience levels (entry, mid, senior, and executive). I used experience_level as the target, one-hot encoded the categorical inputs, standardized salary, and dropped free-text fields and redundant salary columns.

The best overall accuracy was about 68% at C = 100. Predicting “senior” for everyone would yield the score about 64.5%, the share of senior employees in the dataset. With default weights, the SVM identified 95% of seniors. Balancing the class weights helped it recognize entry-level and executive employee classes. Here is a summary:
Metric	Default weights	Balanced weights
Overall accuracy	68%	49%
Entry-level recall	16%	61%
Executive recall	2%	48%


## Running the notebooks
Both notebooks run from top to bottom in Google Colab. I ran the final neural-network experiments on the university GPU cluster using SLURM.
Notebook	Data and runtime
Classification_MLP.ipynb	Upload dogs-vs-cat-small.zip or mount the Drive folder containing it. Select a GPU runtime. The notebook installs PyTorch Lightning and unpacks the images.
Classification_SVM.ipynb	Upload Dataset salary 2024.csv from this repository and run the notebook on a CPU.


The image splits are in dogs-vs-cat-small/. The LNCS report is available as LaTeX source (report.tex) and as a compiled PDF (arikan_burak_can_247248_vision_and_recognition.pdf).
