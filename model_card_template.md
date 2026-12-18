# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details
Developed by: Ben Whetstone
Model Date: 12/13/2026
Model: Version 1
Model Type: RandomForestClassifier
	n_estimators=100
	random_state=343

The model was trained using the Scikit-learn RandomForestClassifier implementation to perform binary classification on census income data.

## Intended Use
This model is intended to predict if an indiviual makes over $50,000 based on demographic information as well as employment, education, working class, and marital status.

This model was made for educational purposes and learning about the process.

It should not be used to support real world use cases that are outside of the scope of the course.

## Training Data

Data from the US Census Bureau was used to train the model using an 80/20 split for training/test data. The target variable was annual income classified as less than, or greater than, $50,000.

## Evaluation Data
20% of the data was held to use for evaluation. 

## Metrics
_Please include the metrics used and your model's performance on those metrics._
The overall model was assessed on Precision, Recall, and F1 score. Also included are slice-based evaluation for categorical features. These are attached in slice_output.txt
Precision: 0.7397 | Recall: 0.6083 | F1: 0.6676

## Ethical Considerations
This model is only intended as an exercise in creating and testing a model. Several categories had populations that returned F1 scores of 1.0 due to lack of representation. There is also a lack of any context, historical, or otherwise to qualify any of the racial, gender, or nationality based categories. This model provides some insight into correlations within the training data but should not be used to make any decisions or forecasts.

## Caveats and Recommendations
Reviewing the slice tests it is clear some categories lack sufficient numbers to reliably evaluate. A larger data set would be recommended for evaluating it for serious use.