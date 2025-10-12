import numpy as np
from sklearn.linear_model import LinearRegression
x = [[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]] # sample
y=[10,20,30,40,50,60,70,80,90,100] # feature
modal=LinearRegression()
modal.fit(x,y)
hours=[]
cont="Y"
while(cont!="N"):

    study_hours=int(input("Enter the number of hours you study? "))
    hours.append(study_hours)
    cont=input("Do you want to continue? ")
One_D=np.array(hours)
Two_D=One_D.reshape(-1,1) # [[1 2 3 4 5 6]], also can be used (1 , 6) where 1 is row and 6 are columns. 
pridiction=modal.predict(Two_D)
print(f"The marks you will gain {pridiction}")


"""for concept understanding
rom sklearn.linear_model import LinearRegression
x = [[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]] # sample, 
y=[10,20,30,40,50,60,70,80,90,100] # feature
These x,y means 10 samples and 10 featurs which means each has one feature. If you use :
from sklearn.linear_model import LinearRegression

# Two features: [study_hours, attendance_percentage]
x = [
    [1, 80],   # Sample 1: 1 hour study, 80% attendance
    [2, 85],   # Sample 2: 2 hours study, 85% attendance  
    [3, 90],   # Sample 3: 3 hours study, 90% attendance
    [4, 75],   # Sample 4: 4 hours study, 75% attendance
    [5, 95],   # Sample 5: 5 hours study, 95% attendance
    [6, 88],   # Sample 6: 6 hours study, 88% attendance
    [7, 92],   # Sample 7: 7 hours study, 92% attendance
    [8, 87],   # Sample 8: 8 hours study, 87% attendance
    [9, 94],   # Sample 9: 9 hours study, 94% attendance
    [10, 98]   # Sample 10: 10 hours study, 98% attendance
]

# Target: Marks obtained
y = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

model = LinearRegression()
model.fit(x, y)

# Prediction with two features
new_student = [[8, 90]]  # 8 hours study, 90% attendance
prediction = model.predict(new_student)
print(f"Predicted marks: {prediction[0]}")
hours=int(input("Enter the number of hours you study? "))
modal=LinearRegression()
modal.fit(x,y)
pridiction=modal.predict([[hours]])
print(f"The marks you will gain {pridiction}")"""

