**Problem 1**

Objective:

The objective for this program is to build a keras Sequential model to implement linear regression using a dataset for diagnosing abnormal spine structure. The dependency of the model on learning rate, batch size, optimizer, and activator function will also be examined.

Features:
•	Uses a sequential deep learning model to predict normal or abnormal spine structure using linear regression.
•	Features plots of the accuracy and loss throughout training.
•	Examines the influence of a change in learning rate, batch size, optimizer, and activator function on the loss and accuracy

Steps:

1. Import dependencies and read in the csv file
 ![image](https://user-images.githubusercontent.com/46935624/81513853-18dafd80-92f1-11ea-95c7-dc2484416dd9.png)

2. Preprocess the data – change categorical data into numeric data, split into x and y datasets, scale data with StandardScaler, and make a train test split.
 ![image](https://user-images.githubusercontent.com/46935624/81513874-44f67e80-92f1-11ea-97c9-990c2c19ff1c.png)

3. Set up an optimizer and a sequential model with a hidden layer and an output layer, then print the loss and accuracy.
 ![image](https://user-images.githubusercontent.com/46935624/81513911-86872980-92f1-11ea-9042-e247dbaebea1.png)

Show the graph on TensorBoard:
 ![image](https://user-images.githubusercontent.com/46935624/81513935-ad456000-92f1-11ea-85c8-8863fbb1d9bd.png)

 ![image](https://user-images.githubusercontent.com/46935624/81513960-d960e100-92f1-11ea-88e4-02d28f52e70b.png)

4. Plot the loss and accuracy from the model’s history.
 ![image](https://user-images.githubusercontent.com/46935624/81513979-ff868100-92f1-11ea-9334-74d2ffc0d2db.png)

Output (step 3-4):
 ![image](https://user-images.githubusercontent.com/46935624/81514008-2ba20200-92f2-11ea-992a-79332d679a43.png)

 ![image](https://user-images.githubusercontent.com/46935624/81514031-4d9b8480-92f2-11ea-9412-6646b36e8c32.png)

 ![image](https://user-images.githubusercontent.com/46935624/81514051-6d32ad00-92f2-11ea-844c-776f4ec7121a.png)
 
Where 0.288… is the loss, and 0.872…  is the accuracy.

5. Change learning rate to 0.0001 from its original value of 0.001.
 ![image](https://user-images.githubusercontent.com/46935624/81514078-93584d00-92f2-11ea-9ef7-e6d82aa8648a.png)

Output (step 5):
 ![image](https://user-images.githubusercontent.com/46935624/81514099-b125b200-92f2-11ea-86f8-4339edcafbbc.png)

 ![image](https://user-images.githubusercontent.com/46935624/81514113-cac6f980-92f2-11ea-8d26-f22ee4faeb08.png)

Where 0.582 is the loss and 0.654 is the accuracy.

6. Change the learning rate back to 0.001, and change the batch size to 64 from its original value of 32.
 ![image](https://user-images.githubusercontent.com/46935624/81514139-f77b1100-92f2-11ea-8d33-311bcff5d13c.png)

Output (step 6):
 ![image](https://user-images.githubusercontent.com/46935624/81514159-111c5880-92f3-11ea-9056-3993df0e257c.png)

Where loss is 0.320 and accuracy is 0.897.

7. Change the batch size back to 32 and change the optimizer to SGD from Adam.
 ![image](https://user-images.githubusercontent.com/46935624/81514178-390bbc00-92f3-11ea-98ec-f2c4a8f9701a.png)

Output (step 7):
 ![image](https://user-images.githubusercontent.com/46935624/81514206-56d92100-92f3-11ea-80f4-bd83af7451ad.png)

Where the loss was 0.417 and accuracy was 0.885.
8. Change the optimizer back to “adam”, change the activation on the final layer to “softmax” from its original value of “sigmoid”.
 ![image](https://user-images.githubusercontent.com/46935624/81514228-75d7b300-92f3-11ea-8cc4-d319036c76a7.png)

Output (step 8):
 ![image](https://user-images.githubusercontent.com/46935624/81514247-9bfd5300-92f3-11ea-9090-992b9bcf87ab.png)

 ![image](https://user-images.githubusercontent.com/46935624/81514265-b5060400-92f3-11ea-8db2-09813a30eef2.png)

 ![image](https://user-images.githubusercontent.com/46935624/81514275-cd761e80-92f3-11ea-9ad5-4eae5fcce599.png)
 
Where the loss is 3.52 and the accuracy is 0.769.

Results:
The loss and accuracy for the original model was fairly good. Increasing the learning rate is supposed to increase the accuracy, but it appears that there was not enough runtime to increase the accuracy from the original model – the model learned too slowly in the given timeframe to achieve good accuracy. Doubling the batch size caused both slightly higher loss and higher accuracy. Using the SGD optimizer instead of the Adam optimizer also slightly increased loss and accuracy. Changing the activation function of the output layer to softmax from sigmoid made the loss skyrocket – this makes sense, because softmax is not designed to be used with binary data like this dataset.

Limitations:
This problem was carried out on a fairly simple data set. Also, there are many more parameters that can be manipulated in more ways than have been done in this problem.

**Problem 2**

Objective:
The objective for this problem is to implement logistic regression on a heart disease diagnosis dataset, normalizing the data first and displaying the loss. Three hyperparameters for the logistic regression will also be examined by recording how changing these hyperparameters changes the accuracy.

Features:
•	Performs a logistic regression on normalized data from a heart disease dataset. 
•	Displays a confusion matrix, which shows the accuracy and loss from the logistic regression.
•	Examines the influence of the C value, class weight, and the type of solver used.

Steps:
1.	Import necessary libraries, read in the dataset and split it into x and y sets, and normalize the data
 ![image](https://user-images.githubusercontent.com/46935624/81514306-07472500-92f4-11ea-8131-80846b6c5ea0.png)

2.	Perform a logistic regression and determine an accuracy score and confusion matrix.
 ![image](https://user-images.githubusercontent.com/46935624/81514331-25ad2080-92f4-11ea-8c99-defac8e51a6b.png)

3.	Display the confusion matrix.
 ![image](https://user-images.githubusercontent.com/46935624/81514367-52f9ce80-92f4-11ea-8b11-0dfa80709fe1.png)

Output (Step 2-3):
 ![image](https://user-images.githubusercontent.com/46935624/81514383-6e64d980-92f4-11ea-8e08-1cd4ede25d0b.png)

 ![image](https://user-images.githubusercontent.com/46935624/81514412-9ce2b480-92f4-11ea-8440-18130df0c81a.png)

4.	Change the C value in the logistic regression model from 1.0 to 10.0
 ![image](https://user-images.githubusercontent.com/46935624/81514434-c1d72780-92f4-11ea-8111-c328a74f54b3.png)

Output (step 4):
 ![image](https://user-images.githubusercontent.com/46935624/81514461-dd423280-92f4-11ea-9ade-e0975f83d03d.png)

5.	Change the C value back to 1.0, and change the class weight to “balanced”.
 ![image](https://user-images.githubusercontent.com/46935624/81514481-f519b680-92f4-11ea-82e4-d6209742e2a0.png)

Output (step 5):
 ![image](https://user-images.githubusercontent.com/46935624/81514493-0c58a400-92f5-11ea-9733-0083354a8002.png)

6.	Change class weight back to None, and change solver to “saga”.
 ![image](https://user-images.githubusercontent.com/46935624/81514507-22fefb00-92f5-11ea-85df-b8689774bd87.png)

Output (Step 6):
 ![image](https://user-images.githubusercontent.com/46935624/81514525-3dd16f80-92f5-11ea-8aa6-d608fb0f5601.png)

Results:
The accuracy at the beginning was 0.64. When the C value was changed from 1 to 10, the accuracy went up to 0.7, meaning that a higher C value seems to increase the accuracy. Changing the class weight to “balanced” from “none” increases the accuracy by a very small amount. Changing the solver used in the logistic regression did not seem to have any effect on the accuracy in this dataset.

Limitations:
The overall accuracy was not ideal, and was only somewhat increased by increasing the C value. Also, the formatting of the displayed confusion matrix is (appropriately) confusing because of formatting issues.

**Problem 3**

Objective:
Implement the image classification with CNN model on the following dataset: https://www.kaggle.com/prasunroy/natural-images
Features:
•	Gives and plots loss and accuracy of validation and testing.
•	Gives accuracy of model after being fitted

Steps:
1.	Pull images from the directories numerical and resized.
 ![image](https://user-images.githubusercontent.com/46935624/81514556-6ce7e100-92f5-11ea-8b09-bdaccf88b98d.png)

2.	Reshape and normalize data
 ![image](https://user-images.githubusercontent.com/46935624/81514585-8852ec00-92f5-11ea-938e-705c7702f200.png)

3.	 Define model evaluate and plot loss and accuracy
 ![image](https://user-images.githubusercontent.com/46935624/81514600-a91b4180-92f5-11ea-8b78-b09911b5e31f.png)

Output (Step 3):
Blue is training, orange is validation.
 ![image](https://user-images.githubusercontent.com/46935624/81514634-ce0fb480-92f5-11ea-89c0-9ff201622792.png)

Results:
The accuracy continually better.  With images dimensions as (100,100) makes training take a long time.  But as seen loss decrease and accuracy increases continually, seems accuracy starts plateauing at around 0.7. 

Limitations:
Training takes a lot of time to fit.  With more time could optimize images dimensions, image focus, loss function, learning rate, neurons, etc.  Also with limitations of the environment, resizing images to anything more than (100,100) threw memory errors. 

** Problem 4**

Objective:
The objective for this problem is to perform sentiment analysis on a dataset containing movie reviews using a convolutional neural network. The accuracy and loss will later be analyzed and compared to the results of an LSTM model using the same dataset. 

Features:
•	The data is preprocessed by tokenizing and padding the text data, and using a label encoder for the sentiment labels.
•	A convolutional neural network is trained on the data, and accuracy and loss is measured.
•	The CNN then analyzes test data with no sentiment information.

Steps
1.	Import necessary libraries, open the data files with pandas, and remove punctuation and uppercase letters from the movie reviews.
 ![image](https://user-images.githubusercontent.com/46935624/81514865-f51ab600-92f6-11ea-8053-94b7fa341a2b.png)

2.	Tokenize and pad the text in the training data, and do the same for the test data. Use a label encoder to fit the sentiment labels and transform them into categorical data.
 ![image](https://user-images.githubusercontent.com/46935624/81514907-25faeb00-92f7-11ea-96f6-aac0fc89b8ee.png)

3.	Split the data into train and test sets, and build the convolutional neural network model.
 ![image](https://user-images.githubusercontent.com/46935624/81514923-3dd26f00-92f7-11ea-8938-7930f96cb3a9.png)

4.	Fit the model and evaluate the accuracy and loss.
 ![image](https://user-images.githubusercontent.com/46935624/81514943-53479900-92f7-11ea-8a9e-e4fece7ddfb1.png)

5.	Fit the given test data to the model and output the results to a csv file.
 ![image](https://user-images.githubusercontent.com/46935624/81514963-6a868680-92f7-11ea-96cc-9ebc191cbfea.png)

Output:
 ![image](https://user-images.githubusercontent.com/46935624/81514996-a02b6f80-92f7-11ea-981c-44253cd10f5c.png)

Results:
The CNN model gave a loss of 0.417 and an accuracy of 0.800. 

Limitations:
Due to runtime, there was only one epoch. Therefore, the accuracy may not be as good as it could potentially be, and it was difficult to graph the change in accuracy and loss per epoch.

**Problem 5**

Objective:
The objective for this problem is to perform sentiment analysis on a dataset containing movie reviews using an LSTM model. The accuracy and loss will later be analyzed and compared to the results of a CNN model using the same dataset. 

Features:
•	The data is preprocessed by tokenizing and padding the text data, and using a label encoder for the sentiment labels.
•	An LSTM neural network is trained on the data, and accuracy and loss is measured.
•	The LSTM model then analyzes test data with no sentiment information.

Steps
1.	Import necessary libraries, open the data files with pandas, and remove punctuation and uppercase letters from the movie reviews.
 ![image](https://user-images.githubusercontent.com/46935624/81515033-d10ba480-92f7-11ea-918a-cbdc278633c3.png)

2.	Tokenize and pad the text in the training data, and do the same for the test data. Use a label encoder to fit the sentiment labels and transform them into categorical data.
 ![image](https://user-images.githubusercontent.com/46935624/81515068-eb458280-92f7-11ea-8a42-cd9738bf00db.png)

3.	Split the data into train and test sets, and build the LSTM model.
 ![image](https://user-images.githubusercontent.com/46935624/81515086-03b59d00-92f8-11ea-8bd0-2c30e49fb787.png)

4.	Fit the model and evaluate the accuracy and loss.
 ![image](https://user-images.githubusercontent.com/46935624/81515120-25168900-92f8-11ea-89cc-22db0f2e8c67.png)

5.	Fit the given test data to the model and output the results to a csv file.
 ![image](https://user-images.githubusercontent.com/46935624/81515153-3fe8fd80-92f8-11ea-8c38-769457196f4a.png)

Output:
 ![image](https://user-images.githubusercontent.com/46935624/81515172-5a22db80-92f8-11ea-8bdc-92d29ec307c4.png)

Results:
The LSTM model gave a loss of 0.417 and an accuracy of 0.803. This is slightly higher than the accuracy that was achieved from the CNN model in the previous problem.

Limitations:
As with the previous problem, due to runtime, there was only one epoch. Therefore, the accuracy may not be as good as it could potentially be, and it was difficult to graph the change in accuracy and loss per epoch.

**Problem 6**

Objective:
The objective of this problem is to determine which model from the previous two problems is best suited for sentiment analysis for the movie review dataset. The hyperparameters will be tuned for the better of the two models. 

Features:
•	A brief comparison of the performance of the CNN model and the LSTM model on the movie review dataset.
•	A grid search to determine the best hyperparameters for the better model.

Steps:
1.	Compare the results for the CNN model and the LSTM model on the movie review dataset from the last two problems.
The results of the two models were quite similar, and the losses were almost exactly equal between the two models. However, the LSTM model had a slightly better accuracy than the CNN model. Therefore, though the two models gave very similar results, the LSTM model was slightly more accurate, and is the model that will be used going forward in this problem. 

2. 2.	Run a grid search on the LSTM model to find the optimal batch size and number of epochs.
 ![image](https://user-images.githubusercontent.com/46935624/81519018-62cdde80-9305-11ea-883b-03cd119ab3e9.png)

Output:
None

Results:
Unfortunately, the grid search took longer than expected (over 6 hours), and there was not enough time to determine the results. However, the code used is included, and what would have been done afterward would be to plug in the batch size and epoch results into the model’s fit function, and print the results for loss and accuracy after these hyperparameters were changed.

Limitations:
The obvious limitation in this case was time – the amount of time to run the grid search was underestimated, so we were not able to complete this part of the lab.

**Problem 7**

Objective:
Apply Autoencoders on MNIST dataset and show the encoding and decoding on a particular image. Document all parts of code.

Features:
•	Get input from MNIST dataset.
•	Create encoder and decoder to create autoencoder
•	Visualize the encoded state
•	Visualize the input and compare to the autoencoder reconstructed output

Steps:
1.	Load, reshape, and normalize MNIST dataset
 ![image](https://user-images.githubusercontent.com/46935624/81514679-1038f600-92f6-11ea-8919-cd2bb70775bb.png)

2.	Create model layers (encoding and decoding) and build autoencoder and encoder model.  Fit the autoencoder.
 ![image](https://user-images.githubusercontent.com/46935624/81514707-378fc300-92f6-11ea-8960-8fb612fcbad4.png)

3.	Visualize the input compared to the autoencoders reconstructed output.  Then visualized the encoded state of the input.  Visualizing the first image of the dataset.
 ![image](https://user-images.githubusercontent.com/46935624/81514729-51310a80-92f6-11ea-99b8-0546caa26158.png)

Output (part 3):
  ![image](https://user-images.githubusercontent.com/46935624/81514771-6e65d900-92f6-11ea-9532-87ce11e1838f.png)

Results:
Successfully visualized and autoencoding MNIST data and showing encoded state of input.  

By Debbie Kirchner, Anil Patel