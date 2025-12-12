import torch
import numpy as np
import torchvision
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import os
import nibabel as nib
from monai.transforms import Resize, CropForegroundd, RandRotate90d, RandFlipd, RandGaussianNoised, Compose
from sklearn.metrics import classification_report
from tqdm import tqdm

class ImageDataset(Dataset):
    def __init__(self, labelPath, imagePath, transforms=None):
        super().__init__()
        self.labelData = pd.read_csv(labelPath)
        self.transforms = transforms
        self.imagesFull = [f.path for f in os.scandir(imagePath) if f.is_dir()]
        self.imagesSplit = []

        split_subject_ids = [str(id) for id in self.labelData['SubjectID'].values]

        for image_path in self.imagesFull:
            folder_name = os.path.basename(image_path)
            temp = folder_name.split('BRATS-PED-')[-1]
            subjectID = temp.split('-')[0]
            if subjectID in split_subject_ids:
                self.imagesSplit.append(image_path)
    
        self.labels = {}
        for i in range(self.labelData.shape[0]):
            self.labels[str(self.labelData['SubjectID'].values[i])] = self.labelData['Label'].values[i]

        self.inputs = {}
        self.subject_ids = []
        
        print("Preprocessing dataset...")
        for image_folder_path in tqdm(self.imagesSplit, leave=False):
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

        # self.spatial_transforms = None
        # self.intensity_transforms = None
        # if self.transforms:
        #     self.spatial_transforms = Compose([
        #         RandRotate90d(keys=["image"], prob=0.5, spatial_axes=(0, 1)),
        #         RandRotate90d(keys=["image"], prob=0.5, spatial_axes=(0, 2)),
        #         RandRotate90d(keys=["image"], prob=0.5, spatial_axes=(1, 2)),
        #         RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
        #         RandFlipd(keys=["image"], prob=0.5, spatial_axis=1),
        #         RandFlipd(keys=["image"], prob=0.5, spatial_axis=2),
        #     ])
            
        #     self.intensity_transforms = Compose([
        #         RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.1),
        #     ])

    def __len__(self):
        return len(self.inputs)
    
    def __getitem__(self, idx):
        # Use the pre-filtered list of subject IDs that have corresponding inputs
        subjectID = list(self.inputs.keys())[idx]
        label = self.labels[subjectID]
        
        # Get the tensor
        tensor = self.inputs[subjectID].clone()
        
        # # Apply the pre-defined transforms if they exist
        # if self.spatial_transforms and self.intensity_transforms:
        #     # Apply spatial transforms to all 5 channels
        #     data_dict_spatial = {"image": tensor}
        #     transformed_spatial = self.spatial_transforms(data_dict_spatial)
            
        #     # Separate image and segmentation mask for intensity transforms
        #     image_channels = transformed_spatial["image"][:4]
        #     seg_channel = transformed_spatial["image"][4:5]
            
        #     # Apply intensity transforms only to the 4 image channels
        #     data_dict_intensity = {"image": image_channels}
        #     transformed_intensity = self.intensity_transforms(data_dict_intensity)
            
        #     # Recombine the fully transformed tensor
        #     tensor = torch.cat([transformed_intensity["image"], seg_channel], dim=0)
        
        return tensor, torch.tensor(label, dtype=torch.long)


testDataset = ImageDataset('data/subject_labels.csv','data/images/nifty')
torch.save(testDataset,f'data/images/torch/test.pth')