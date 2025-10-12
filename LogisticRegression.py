from sklearn.linear_model import LogisticRegression

X=[[1],[2],[3],[4],[5]] #study hours 
Y=[0,0,1,1,1] # pass/fail

modal=LogisticRegression()
modal.fit(X,Y)

New=float(input("Enter a number: "))
prediction=modal.predict([[New]])
if(prediction==0):
    print("Good Luck! Try Next Time")
    print(prediction)
else:
    print("Congratulations! You are passed")
    print(prediction)