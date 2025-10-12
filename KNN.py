from sklearn.neighbors import KNeighborsClassifier

study_play_hours=[
    [2,10],
    [3,9],
    [4,10],
    [8,2],
    [9,3]
]
Result=[0,0,1,1,1]

modal=KNeighborsClassifier()
modal.fit(study_play_hours, Result)

Std_hours=float(input("Enter the number of hours you studied: "))

ply_hours=float(input("Enter the number of hours you played: "))

pred=modal.predict([[Std_hours, ply_hours]])
if(pred==0):
    print("You are failed")
else:
    print(
        "You are passed!"
    )
