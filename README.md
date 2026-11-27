# Detecting Spam Emails Using TensorFlow in Python

# Project Overview

Email communication is an essential part of modern business and personal communication. However, the increasing volume of unsolicited and fraudulent emails, commonly known as spam, presents significant challenges to email users.

Spam emails may contain misleading information, unwanted advertisements, phishing attempts and potentially harmful links. Identifying and filtering these messages is important for improving email security and user experience.

This project focuses on developing a deep learning model that automatically classifies emails into two categories:

Spam: Unsolicited or unwanted emails.

Ham: Legitimate emails that are not spam.

The project uses Natural Language Processing (NLP) techniques to process email messages and a Long Short-Term Memory (LSTM) neural network developed with TensorFlow/Keras to learn patterns in the text and make predictions.

# Aim and Objectives

# Aim

To develop a deep learning model capable of automatically detecting and classifying spam emails using TensorFlow and Python.

# Objectives

The specific objectives were to:

Import and prepare the necessary Python libraries for data analysis and model development.

Load and explore the email dataset.

Examine the distribution of spam and ham emails.

Balance the dataset to address class imbalance.

Clean and preprocess the email text.

Visualise frequently occurring words using WordCloud.

Convert textual data into numerical sequences through tokenisation and padding.

Develop an LSTM-based neural network using TensorFlow.

Train and evaluate the model.

Assess the model's classification performance.

# Dataset Description

The project uses a CSV dataset named spam_ham_dataset.csv.

The dataset contains email messages classified into two categories:

Category

Description

Ham

Legitimate emails that are not spam

Spam

Unsolicited or unwanted emails

The main columns used in the project are:

Column

Description

label

Email classification (spam or ham)

text

Actual email message

The dataset was loaded into a Pandas DataFrame for exploration and preprocessing.

# Tools and Technologies

The following tools and libraries were used:

Tool/Library

Purpose

Python

Primary programming language

Anaconda

Python environment and package management

Jupyter Notebook

Development environment

NumPy

Numerical operations

Pandas

Data loading and manipulation

Matplotlib

Data visualisation

Seaborn

Statistical visualisation

NLTK

Natural Language Processing and stopword removal

WordCloud

Text visualisation

Scikit-learn

Dataset splitting

TensorFlow/Keras

Deep learning model development and training

# Methodology and Implementation

The project followed a series of data preparation, text preprocessing, model development and evaluation stages.

## 1. Importing Required Libraries

The necessary Python libraries were imported to support data manipulation, visualisation, natural language processing and deep learning.

NLTK was also used to download the English stopwords dataset required during text preprocessing.

## 2. Loading and Exploring the Dataset

The CSV file was loaded using Pandas.

The dataset was explored to examine its structure and the distribution of spam and ham messages.

A Seaborn count plot was used to visualise the number of emails belonging to each category. This helped identify the imbalance between the two classes.

## 3. Balancing the Dataset

The initial dataset contained more ham emails than spam emails.

To address this imbalance, the majority class (ham) was downsampled to match the number of spam emails.

The following steps were performed:

Ham and spam messages were separated.

Ham messages were randomly downsampled using random_state=42.

Both categories were combined into a new balanced dataset.

A count plot was generated to confirm the balanced distribution.

The resulting balanced dataset contained 2,998 email records, with equal representation of spam and ham messages.

## 4. Text Cleaning and Preprocessing

Text preprocessing was performed to remove unnecessary elements and prepare email messages for model development.

The following operations were carried out:

Removal of the word 'Subject': The word was removed from the email text.

Punctuation removal: Python's string.punctuation was used to identify and remove punctuation marks.

Stopword removal: NLTK's English stopwords list was used to remove common words that may contribute less to the classification task.

Lowercase conversion: Remaining words were converted to lowercase to maintain consistency.

These operations helped standardise the email text before tokenisation.

## 5. WordCloud Visualisation

WordCloud was used to visualise frequently occurring words in the email messages.

Separate word clouds were generated for:

Ham emails.

Spam emails.

This provided a visual representation of common words within each category and helped explore differences in the language used in spam and legitimate messages.

## 6. Tokenisation and Padding

Since deep learning models require numerical inputs, the cleaned email messages were converted into numerical sequences.

The dataset was divided into training and testing subsets using Scikit-learn's train_test_split() function.

The following split was used:

Training data: 80%

Testing data: 20%

Random state: 42

A Keras Tokenizer was fitted on the training text to assign numerical values to unique words.

The resulting text sequences were converted into numerical representations.

Padding was then applied to ensure that all sequences had a uniform length of 100.

The following parameters were used:

Parameter

Value

Maximum sequence length

100

Padding

Post-padding

Truncating

Post-truncating

Training split

80%

Testing split

20%

Random state

42

Finally, the target labels were converted into binary values:

Ham = 0

Spam = 1

## 7. Developing the Deep Learning Model

A Sequential neural network architecture was developed using TensorFlow/Keras.

The model consists of four main layers:

Layer

Configuration

Purpose

Embedding

32 dimensions

Converts numerical word representations into dense vectors

LSTM

16 units

Learns relationships and patterns within email text sequences

Dense

32 neurons, ReLU activation

Learns additional patterns from extracted features

Output

1 neuron, Sigmoid activation

Produces a probability for spam or ham classification

The LSTM layer enables the model to process sequences of words and learn patterns within email messages.

The final sigmoid activation produces a probability between 0 and 1 for binary classification.

Model Compilation

The model was compiled using the following configuration:

Parameter

Value

Loss function

Binary Crossentropy

Optimiser

Adam

Evaluation metric

Accuracy

Binary Crossentropy was selected because the project involves binary classification.

The model summary showed approximately 1,278,625 trainable parameters.

## 8. Training the Model

The model was trained using the following configuration:

Parameter

Value

Maximum epochs

20

Batch size

32

Optimiser

Adam

Loss function

Binary Crossentropy

Evaluation metric

Accuracy

Two callback mechanisms were implemented to support training optimisation.

EarlyStopping

Monitored validation accuracy.

Stopped training when there was no improvement for three consecutive epochs.

Used restore_best_weights=True to retain the weights from the epoch with the best validation accuracy.

ReduceLROnPlateau

Monitored validation loss.

Reduced the learning rate by half when improvement stopped for two consecutive epochs.

These callbacks were included to support training optimisation and help reduce overfitting.

Experimental Results

Dataset and Model Information

Description

Result

Total balanced dataset

2,998

Training samples

2,398

Testing samples

600

Maximum sequence length

100

Vocabulary size

39,840

Maximum training epochs

20

Actual epochs completed

4

Model Training Performance

The model completed four epochs before EarlyStopping terminated the training process.

Epoch

Training Accuracy

Validation Accuracy

1

62.93%

95.17%

2

94.41%

94.50%

3

95.29%

95.00%

4

95.54%

91.33%

The highest validation accuracy was recorded during the first epoch.

## Final Evaluation Results

The model was evaluated using the test sequences and their corresponding labels.

Evaluation Metric

Result

Test Loss

0.2962

Test Accuracy

95.17%

The model achieved approximately 95.17% accuracy on the evaluation dataset.

This indicates that the model correctly classified approximately 95 out of every 100 evaluated emails.

An accuracy graph was also generated to compare training accuracy and validation accuracy across the completed epochs.

## Discussion of Results

The model demonstrated a strong ability to distinguish between spam and legitimate emails, achieving approximately 95.17% accuracy.

However, the training history revealed differences between training and validation performance.

Training accuracy increased progressively from 62.93% in the first epoch to 95.54% in the fourth epoch.

Validation accuracy, on the other hand, fluctuated and declined to 91.33% by the fourth epoch.

This behaviour suggests possible overfitting, whereby the model continues improving its performance on training data without achieving corresponding improvements on unseen data.

EarlyStopping was activated after four epochs because validation accuracy did not improve over three consecutive epochs.

The best validation accuracy was 95.17%, recorded during the first epoch. The callback restored the model weights associated with that performance.

Although the model performed well, further experimentation may improve its generalisation ability.

Challenges and Limitations

Some challenges and limitations associated with the project include:

Class imbalance: The original dataset contained unequal numbers of spam and ham emails. Downsampling was necessary to create a balanced dataset.

Text preprocessing: Email messages contain different writing styles, punctuation, formatting and vocabulary, making text cleaning an important part of the process.

Model overfitting: The training history showed increasing training accuracy alongside fluctuating validation accuracy, suggesting possible overfitting.

Training duration: EarlyStopping terminated training after four epochs instead of the maximum 20 epochs.

Dataset size: The balanced dataset contained 2,998 records, which may limit the variety of examples available for training a deep learning model.

# Recommendations for Improvement

The following improvements could be explored in future versions of the project:

Experiment with different LSTM units and embedding dimensions.

Explore alternative sequence lengths.

Introduce dropout layers to help reduce overfitting.

Experiment with different learning rates and batch sizes.

Explore stemming or lemmatisation as additional text preprocessing techniques.

Evaluate the model using precision, recall, F1-score and a confusion matrix.

Test the model on additional email datasets to assess its ability to generalise.

# Conclusion

This project demonstrated the application of Natural Language Processing and deep learning techniques to automatically detect spam emails using TensorFlow and Python.

Through data exploration, class balancing, text cleaning, tokenisation and padding, an LSTM-based neural network was developed and trained to classify emails as spam or ham.

The model achieved a test accuracy of approximately 95.17%, demonstrating its ability to identify spam and legitimate email messages within the evaluation dataset.

The project provided practical experience in data preprocessing, text visualisation, NLP, deep learning model development, model training and evaluation.

Overall, it demonstrated how deep learning can be applied to text classification problems and contribute to improving email filtering and security.

## Project Focus: Deep Learning | Natural Language Processing | TensorFlow | LSTM | Text Classification | Spam Detection
