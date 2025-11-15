# model.py
import torch
import torch.nn as nn
from torchvision import models

class DeepfakeDetector(nn.Module):
    """
    This class defines the deepfake detection model which combines a pre-trained
    ResNeXt model for spatial feature extraction and an LSTM for temporal analysis.
    """
    def __init__(self, pretrained=True, lstm_hidden_size=256, lstm_layers=2):
        super(DeepfakeDetector, self).__init__()

        # --- 1. ResNeXt Backbone for Spatial Feature Extraction ---
        # Load a pre-trained ResNeXt50 model from torchvision
        resnext = models.resnext50_32x4d(weights=models.ResNeXt50_32X4D_Weights.DEFAULT if pretrained else None)

        # The ResNeXt model outputs 2048 features before its final classification layer.
        # We will use these features as input to our LSTM.
        self.feature_extractor = nn.Sequential(*list(resnext.children())[:-1])
        
        # We define the size of the feature vector from ResNeXt
        resnext_feature_size = 2048

        # --- 2. LSTM Head for Temporal Analysis ---
        # The LSTM will process the sequence of features extracted from each frame.
        self.lstm = nn.LSTM(
            input_size=resnext_feature_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,  # This makes the input shape (batch, seq_len, features)
            bidirectional=True # Bidirectional LSTM can look forwards and backwards in the sequence
        )

        # --- 3. Final Classifier ---
        # The output from the LSTM is fed into a linear layer to get the final prediction.
        # We multiply hidden_size by 2 because the LSTM is bidirectional.
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden_size * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 1), # Output is a single value (a "logit")
            nn.Sigmoid() # Squashes the output to a probability between 0 and 1
        )

    def forward(self, x):
        """
        Defines the forward pass of the model.
        x shape: (batch_size, num_frames, channels, height, width)
        """
        # Get the batch size and number of frames from the input tensor
        batch_size, num_frames, C, H, W = x.shape

        # --- Step 1: Feature Extraction ---
        # Reshape the input to process all frames at once through the ResNeXt model.
        x = x.view(batch_size * num_frames, C, H, W)
        
        # Pass the frames through the feature extractor
        features = self.feature_extractor(x)
        
        # Flatten the features
        features = features.view(batch_size * num_frames, -1)

        # --- Step 2: Sequence Processing ---
        # Reshape the features back into a sequence for the LSTM.
        features = features.view(batch_size, num_frames, -1)
        
        # Pass the sequence of features through the LSTM
        lstm_out, _ = self.lstm(features)

        # --- Step 3: Classification ---
        # We only need the output from the last frame of the sequence.
        final_features = lstm_out[:, -1, :]
        
        # Pass the final features through the classifier to get the prediction
        output = self.classifier(final_features)
        
        return output.squeeze(1)