#-------------------------------------------------------------------------
# AUTHOR: Stella Sinlao
# FILENAME: knn.py
# SPECIFICATION: get the LOO-CV error rate
# FOR: CS 4210- Assignment #2
# TIME SPENT: 30 minutes
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd

#Reading the data in a csv file using pandas
db = []
df = pd.read_csv('email_classification.csv')
for _, row in df.iterrows():
    db.append(row.tolist())

errors = 0

#Loop your data to allow each instance to be your test set
for i in db:
    leave_one_out = False
    #Add the training features to the 20D array X removing the instance that will be used for testing in this iteration.
    #For instance, X = [[1, 2, 3, 4, 5, ..., 20]].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here
    X = []
    for num in db:
        if num == i and not leave_one_out:
            leave_one_out = True
        else:
            features = []
            for k in range(20):
                features.append(float(num[k]))
            X.append(features)
    #Transform the original training classes to numbers and add them to the vector Y.
    #Do not forget to remove the instance that will be used for testing in this iteration.
    #For instance, Y = [1, 2, ,...].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here
    Y = []
    leave_one_out = False
    for num in db:
        if num == i and not leave_one_out:
            leave_one_out = True
        else:
            label = num[20]
            if str(label) == "spam":
                Y.append(1)
            else:
                Y.append(0)

    #Store the test sample of this iteration in the vector testSample
    #--> add your Python code here
    testSample = []
    for k in range(20):
        testSample.append(float(i[k]))
    true_label = i[20]
    if str(true_label) == "spam":
        true_label_num = 1
    else:
        true_label_num = 0
    #Fitting the knn to the data using k = 1 and Euclidean distance (L2 norm)
    #--> add your Python code here
    clf = KNeighborsClassifier(n_neighbors=1, metric='euclidean')
    clf.fit(X, Y)

    #Use your test sample in this iteration to make the class prediction. For instance:
    #class_predicted = clf.predict([[1, 2, 3, 4, 5, ..., 20]])[0]
    #--> add your Python code here
    class_predicted = clf.predict([testSample])[0]

    #Compare the prediction with the true label of the test instance to start calculating the error rate.
    #--> add your Python code here
    if int(class_predicted) != int(true_label_num):
        errors += 1

#Print the error rate
#--> add your Python code here
error_rate = errors / len(db)
print(f"LOO-CV error rate: {error_rate}")