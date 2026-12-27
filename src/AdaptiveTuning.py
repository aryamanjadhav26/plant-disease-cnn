import numpy as np
from sklearn.linear_model import LinearRegression


#Checks validation accuracy for the last 2  epochs using a regression model.
#Returns trend slope and variance.
def analyzeAccuracyTrend(theValAccHistory):
    if len(theValAccHistory) < 3:
        return 0, 0

    X = np.arange(len(theValAccHistory)).reshape(-1, 1)
    y = np.array(theValAccHistory).reshape(-1, 1)

    aModel = LinearRegression()
    aModel.fit(X, y)
    theSlope = aModel.coef_[0][0]
    theVariance = np.var(y)

    return theSlope, theVariance

#Adjusts learning rate and dropout based on accuracy trends returned by the above function

def adjustHyperparameters(aOptimizer, aModel, theSlope, theVariance, aBaseLr, aBaseDropout, aStrategy="default"):
    for paramGroup in aOptimizer.param_groups:
        theCurrentLr = paramGroup['lr']

    newLr, newDropout = theCurrentLr, aModel.aDropoutRate

    if theSlope < -0.005:
        newLr = max(theCurrentLr * 0.8, aBaseLr * 0.5)
    elif theSlope < -0.002:
        newLr = max(theCurrentLr * 0.9, aBaseLr * 0.75)

    elif theVariance > 0.003:
        newLr = max(theCurrentLr * 0.85, aBaseLr * 0.75)
    if theSlope > 0.001:
        newLr = min(theCurrentLr * (1.01 + 0.2 * theSlope), aBaseLr * 1.5)

    if theSlope < -0.005 and theVariance < 0.002:
        newDropout = min(aModel.aDropoutRate + 0.03, 0.6)
    elif theSlope < -0.002:
        newDropout = min(aModel.aDropoutRate + 0.02, 0.5)
        
    elif theSlope > 0 and theVariance < 0.002:
        newDropout = max(aModel.aDropoutRate - 0.01, aBaseDropout)

    for paramGroup in aOptimizer.param_groups:
        paramGroup['lr'] = newLr

    aModel.aDropoutRate = newDropout
    aModel.dropout.p = newDropout
    print(f"Adjusted LR: {newLr:.6f}, Dropout: {newDropout:.2f}")
    return newLr, newDropout
