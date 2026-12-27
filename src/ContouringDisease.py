import os
import cv2
import time
import json
import numpy as np
from tqdm import tqdm
import pywt
from ConfigLoader import config

class ExperimentViewer:
    # logs stuff about experiments with time and other informations
    def __init__(self,logDir="logs"):
        self.logDir=logDir
        os.makedirs(logDir,exist_ok=True)
        self.logs={"preprocessing":{},"feature_extraction":{},"training":{},"evaluation":{},"comparisons":{}}

    def logFeatureExtraction(self,aMethod,theTimeTaken,aDetails=None):
        self.logs["feature_extraction"][aMethod]={
            "time_taken_sec":round(theTimeTaken,2),
            "details":aDetails if aDetails else "N/A"
        }

    def saveLogs(self,aFileName="experiment_results.json"):
        logPath=os.path.join(self.logDir,aFileName)
        with open(logPath,"w")as f:
            json.dump(self.logs,f,indent=4)

aViewer=ExperimentViewer()

class ImageProcessor:
    #class to do image processing with chain of steps
    def __init__(self,aNextProcessor=None):
        self.nextProcessor=aNextProcessor

    def process(self,aImage,aInputPath):
        if self.nextProcessor:
            return self.nextProcessor.process(aImage,aInputPath)
        return aImage

class HistogramEqualizationProcessor(ImageProcessor):
    def process(self,aImage,aInputPath):
        aGray=cv2.cvtColor(aImage,cv2.COLOR_BGR2GRAY)
        theHist,bins=np.histogram(aGray.flatten(),256,[0,256])
        theCdf=theHist.cumsum()
        theCdfNormalized=(255*(theCdf-theCdf.min())/(theCdf.max()-theCdf.min())).astype(np.uint8)
        aEqualized=theCdfNormalized[aGray]
        aImage=cv2.merge([aEqualized,aEqualized,aEqualized])
        return super().process(aImage,aInputPath)

class KMeansSegmentationProcessor(ImageProcessor):
    def process(self,aImage,aInputPath):
        pixelValues=aImage.reshape((-1,3))
        pixelValues=np.float32(pixelValues)
        k=3
        theCriteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,100,0.2)
        _,labels,centers=cv2.kmeans(pixelValues,k,None,theCriteria,10,cv2.KMEANS_RANDOM_CENTERS)
        centers=np.uint8(centers)
        segmentedImage=centers[labels.flatten()]
        aImage=segmentedImage.reshape(aImage.shape)
        return super().process(aImage,aInputPath)

class ContourTracingProcessor(ImageProcessor):
    def process(self,aImage,aInputPath):
        aGray=cv2.cvtColor(aImage,cv2.COLOR_BGR2GRAY)
        aBlurred=cv2.GaussianBlur(aGray,(5,5),0)
        aEdged=cv2.Canny(aBlurred,50,150)
        contours,_=cv2.findContours(aEdged,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contourImage=np.zeros_like(aImage)
        cv2.drawContours(contourImage,contours,-1,(0,255,0),2)
        return super().process(contourImage,aInputPath)

class DWTProcessor(ImageProcessor):
    def process(self,aImage,aInputPath):
        theStartTime=time.time()
        aGray=cv2.cvtColor(aImage,cv2.COLOR_BGR2GRAY)
        coeffs2=pywt.dwt2(aGray,'haar')
        LL,(LH,HL,HH)=coeffs2
        theProcessingTime=time.time()-theStartTime
        aViewer.logFeatureExtraction("DWT",theProcessingTime)
        return super().process(LL,aInputPath)

class PCAProcessor(ImageProcessor):
    def process(self,aImage,aInputPath):
        theStartTime=time.time()
        theImageFlattened=aImage.reshape(aImage.shape[0],-1)
        theMean=np.mean(theImageFlattened,axis=0)
        centeredData=theImageFlattened-theMean
        covarianceMatrix=np.cov(centeredData,rowvar=False)
        eigenValues,eigenVectors=np.linalg.eig(covarianceMatrix)
        idx=np.argsort(eigenValues)[::-1]
        eigenVectors=eigenVectors[:,idx]
        pcaImage=np.dot(centeredData,eigenVectors[:,:1])
        pcaImage=pcaImage.reshape(aImage.shape)
        theProcessingTime=time.time()-theStartTime
        aViewer.logFeatureExtraction("PCA",theProcessingTime)
        return super().process(pcaImage,aInputPath)

class GLCMProcessor(ImageProcessor):
    def process(self,aImage,aInputPath):
        theStartTime=time.time()
        aGray=cv2.cvtColor(aImage,cv2.COLOR_BGR2GRAY)
        aGray=(aGray*255).astype(np.uint8)
        glcmMatrix=np.zeros((256,256))
        for i in range(aGray.shape[0]-1):
            for j in range(aGray.shape[1]-1):
                pixel1=aGray[i,j]
                pixel2=aGray[i,j+1]
                glcmMatrix[pixel1,pixel2]+=1
        glcmMatrix=glcmMatrix/glcmMatrix.sum()
        theProcessingTime=time.time()-theStartTime
        aViewer.logFeatureExtraction("GLCM",theProcessingTime)
        return super().process(aImage,aInputPath)

processingChain=config['processing_chain']
aImageProcessorChain=None

if processingChain['glcm']:
    aImageProcessorChain=GLCMProcessor(aImageProcessorChain)
if processingChain['pca']:
    aImageProcessorChain=PCAProcessor(aImageProcessorChain)
if processingChain['dwt']:
    aImageProcessorChain=DWTProcessor(aImageProcessorChain)
if processingChain['contour_tracing']:
    aImageProcessorChain=ContourTracingProcessor(aImageProcessorChain)
if processingChain['kmeans_segmentation']:
    aImageProcessorChain=KMeansSegmentationProcessor(aImageProcessorChain)
if processingChain['histogram_equalization']:
    aImageProcessorChain=HistogramEqualizationProcessor(aImageProcessorChain)
if aImageProcessorChain is None:
    aImageProcessorChain=ImageProcessor()

def processImages(aInputDir,aOutputDir):
    for root,dirs,files in os.walk(aInputDir):
        for file in tqdm(files,desc=f"Processing {os.path.basename(aInputDir)}"):
            if file.lower().endswith(('.png','.jpg','.jpeg')):
                aInputPath=os.path.join(root,file)
                theRelativePath=os.path.relpath(root,aInputDir)
                outputCategoryDir=os.path.join(aOutputDir,theRelativePath)
                os.makedirs(outputCategoryDir,exist_ok=True)
                aOutputPath=os.path.join(outputCategoryDir,file)

                try:
                    aImage=cv2.imread(aInputPath,cv2.IMREAD_UNCHANGED)

                    if aImage is None:
                        continue

                    if len(aImage.shape)<2:
                        continue

                    if len(aImage.shape)==2:
                        aImage=cv2.cvtColor(aImage,cv2.COLOR_GRAY2RGB)
                    elif aImage.shape[-1]==4:
                        aImage=cv2.cvtColor(aImage,cv2.COLOR_RGBA2RGB)

                    targetSize=(128,128)
                    if aImage.shape[:2]!=targetSize:
                        aImage=cv2.resize(aImage,targetSize,interpolation=cv2.INTER_AREA)

                    if len(aImage.shape)==2:
                        aImage=cv2.cvtColor(aImage,cv2.COLOR_GRAY2RGB)

                    cv2.imwrite(aOutputPath,aImage)

                except Exception as e:
                    pass

def runProcessing():
    processImages(config['preprocessing']['output_directory'],config['enhanced_data']['output_directory'])
    aViewer.saveLogs()