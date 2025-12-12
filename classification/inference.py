import torch
import numpy as np
import torchvision
from classification.swin.swinModel import SwinClassifier
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import os
import nibabel as nib
from monai.transforms import Resize, CropForegroundd, RandRotate90d, RandFlipd, RandGaussianNoised, Compose
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
import matplotlib.pyplot as plt

import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import random
from sklearn.metrics import accuracy_score


class ImageDataset(Dataset):
    def __init__(self, labelPath, imagePath, transforms=None):
        super().__init__()
        self.labelData = pd.read_csv(labelPath)
        self.transforms = transforms
        self.imagesFull = [f.path for f in os.scandir(imagePath) if f.is_dir()]
    
        self.labels = {}
        for i in range(self.labelData.shape[0]):
            self.labels[str(self.labelData['SubjectID'].values[i])] = self.labelData['Label'].values[i]

        self.inputs = {}
        self.subject_ids = []
        
        print("Preprocessing dataset...")
        for image_folder_path in tqdm(self.imagesFull, leave=False):
            folder_name = os.path.basename(image_folder_path)
            temp = folder_name.split('BRATS-PED-')[-1]
            subjectID = temp.split('-')[0]
            self.subject_ids.append(subjectID)
            
            images = [f.path for f in os.scandir(image_folder_path) if f.is_file()]
            holder = {}
            for image_path in images:
                image_name = os.path.basename(image_path)
                nibImage = nib.load(image_path)
                npImage = nibImage.get_fdata()
                tensorImage = torch.tensor(npImage, dtype=torch.float32)
                
                if '0000.nii.gz' in image_name:
                    holder['fl'] = tensorImage.unsqueeze(0)
                elif '0001.nii.gz' in image_name:
                    holder['t1'] = tensorImage.unsqueeze(0)
                elif '0002.nii.gz' in image_name:
                    holder['t1ce'] = tensorImage.unsqueeze(0)
                elif '0003.nii.gz' in image_name:
                    holder['t2'] = tensorImage.unsqueeze(0)
                else:
                    holder['seg'] = tensorImage.unsqueeze(0)
            
            if len(holder) == 5 and (holder['seg'].sum() > 0):
                concatHolder = torch.cat([holder['fl'], holder['t1'], holder['t1ce'], holder['t2'], holder['seg']], dim=0)
                data_dict = {"image": concatHolder, "mask": holder['seg']}
                
                cropper = CropForegroundd(keys=["image"], source_key="mask", margin=5)
                cropped_data = cropper(data_dict)

                image_channels = cropped_data["image"][:4]
                mask_channel = cropped_data["image"][4:5]

                img_resizer = Resize(spatial_size=(64, 64, 64), mode="trilinear", align_corners=True)
                resized_images = img_resizer(image_channels)

                mask_resizer = Resize(spatial_size=(64, 64, 64), mode="nearest")
                resized_mask = mask_resizer(mask_channel)

                resized_tensor = torch.cat([resized_images, resized_mask], dim=0)
                self.inputs[subjectID] = resized_tensor

    def __len__(self):
        return len(self.inputs)
    
    def __getitem__(self, idx):
        # Use the pre-filtered list of subject IDs that have corresponding inputs
        subjectID = list(self.inputs.keys())[idx]
        label = self.labels[subjectID]
        
        # Get the tensor
        tensor = self.inputs[subjectID].clone()
        
        return tensor, torch.tensor(label, dtype=torch.long)


def train_XGBoost(trainPath, valPath, testPath):
    trainData = pd.read_csv(trainPath)
    val = pd.read_csv(valPath)
    tested = pd.read_csv(testPath)
    indexTest = tested['SubjectID'].astype(str).tolist()
    indexVal = val['SubjectID'].astype(str).tolist()
    indexTrain = trainData['SubjectID'].astype(str).tolist()
    trainData.drop(columns=['SubjectID'],inplace=True)
    val.drop(columns=['SubjectID'],inplace=True)
    tested.drop(columns=['SubjectID'],inplace=True)
    featuresTrain = trainData.iloc[:,:-1]
    trainLabel = trainData.iloc[:,-1].values
    featuresVal = val.iloc[:,:-1]
    valLabel = val.iloc[:,-1].values
    featuresTest = tested.iloc[:,:-1]
    testLabel = tested.iloc[:,-1].values

    modelXGB = xgb.XGBClassifier(
        objective="binary:logistic",  
        eval_metric="logloss",        
        max_depth=7,                  
        min_child_weight=3,           
        subsample=0.81,               
        colsample_bytree=0.67,        
        learning_rate=0.05,           
        n_estimators=500,             
        reg_alpha=0.5,                
        reg_lambda=1.1,               
        gamma=0.4,                    
        tree_method='hist',
        device='cpu',                 
        scale_pos_weight=1,           
        random_state=42,
        verbosity=0
    )

    modelXGB.fit(
        featuresTrain, trainLabel,
        eval_set=[(featuresVal, valLabel)],
        verbose=False
    )

    probsXGB = modelXGB.predict_proba(featuresTest)[:, 1]
    trainOut = modelXGB.predict(featuresTrain)
    valOut = modelXGB.predict(featuresVal)
    testOut = modelXGB.predict(featuresTest)

    return probsXGB, trainOut, valOut, testOut, indexTest, indexTrain, indexVal, testLabel, valLabel, trainLabel, featuresTrain, featuresVal, featuresTest

def test_with_probabilities(model, testLoader, device):
    model.eval()
    all_labels = []
    all_probabilities = []
    
    with torch.no_grad():
        for inputs, labels in testLoader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            
            probabilities = torch.sigmoid(outputs)
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    return all_probabilities, all_labels

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    trainPath = 'data/csv/features_train.csv'
    valPath = 'data/csv/features_validation.csv'
    testPath = 'data/csv/features_test.csv'

    testDataset = torch.load('data/images/torch/test.pth',weights_only=False)
    order = testDataset.subject_ids
    
    batch_size = 1
    test_loader = DataLoader(testDataset, batch_size=batch_size, shuffle=False)

    probsXGB, trainOut, valOut, testOut, indexTest, indexTrain, indexVal, testLabel, valLabel, trainLabel, featuresTrain, featuresVal, featuresTest = train_XGBoost(trainPath, valPath, testPath)
    
    print("Training accuracy:", accuracy_score(trainLabel, trainOut))
    print("Validation accuracy:", accuracy_score(valLabel, valOut))
    print("Test accuracy:", accuracy_score(testLabel, testOut))

    probs = []

    for i in range(1,6):
        model = SwinClassifier().to(device)
        best_weights_path = f"classification/weights/swin/{i}_swin.pth"
        model.load_state_dict(torch.load(best_weights_path, map_location=device))
        model.eval()
        
        probabilities, _ = test_with_probabilities(model, test_loader, device)
            
        
        reordered_probabilities = []
        for subject_id in indexTest:
            if subject_id in order:
                index = order.index(subject_id)
                reordered_probabilities.append(probabilities[index])

        
        # Combine probabilities
        deepLearningProbs = np.array([prob.item() for prob in reordered_probabilities])
        avg_combined_probabilities = (deepLearningProbs + probsXGB) / 2
        probs.append(avg_combined_probabilities)

    finalProbs = np.mean(probs, axis=0)
    finalOut = np.round(finalProbs)
    print("Test accuracy:", accuracy_score(testLabel, finalOut))

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    main()





    

