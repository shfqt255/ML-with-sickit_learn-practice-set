from sklearn.tree import DecisionTreeClassifier

x=[
    [1,2],
    [2,3],
    [6,5],
    [9,0]
]
y=[0,1,1,1]

modal=DecisionTreeClassifier()
modal.fit(x,y)
Std_hours=float(input("Enter the number of hours you studied: "))

ply_hours=float(input("Enter the number of hours you played: "))

prediction=modal.predict([[Std_hours, ply_hours]])
if(prediction==0):
    print("You are failed")
else:
    print(
        "You are passed!"
    )
