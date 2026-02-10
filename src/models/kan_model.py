"""
KAN-based Image Classification Model for IoT Devices.
This module implements a lightweight Kolmogorov-Arnold Network architecture 
optimized for person detection on resource-constrained devices.

Author: Oleksandr Kuznetsov
Date: March 2025

Adaptations for using MobileNetV2 as feature extractor.

Changed by: Daniele Faggi
Date: September 2025

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from kan import KAN
import numpy as np
import torchvision

from torch.quantization import fuse_modules

from torchvision.ops.misc import SqueezeExcitation # Modulo originale

from torchvision.ops.misc import ConvNormActivation
import torch.quantization
import torch.nn as nn

class StochasticDepth(nn.Module):
    """
    Implements Stochastic Depth regularization technique.
    During training, randomly drops entire layers with probability p.
    """
    def __init__(self, drop_prob=0.0):
        super(StochasticDepth, self).__init__()
        self.drop_prob = drop_prob
        
    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device) < keep_prob
        return x * random_tensor / keep_prob

class MobileNetV2Preprocessor(nn.Module):
    """
    Preprocessing module using MobileNetV2 to convert image features to format suitable for KAN.
    Leverages pretrained MobileNetV2 for efficient feature extraction.
    """
    def __init__(self, output_features=48,  
                 pretrained=True, freeze_mobilenet=True):
        super(MobileNetV2Preprocessor, self).__init__()
        
        # Load pretrained MobileNetV2 model
        # self.mobilenet = torchvision.models.mobilenet_v2(pretrained=pretrained)        
        self.mobilenet = torchvision.models.mobilenet_v2(pretrained=pretrained)
        self.mobilenet.classifier = nn.Sequential()  # Rimuove il classificatore
        
        # Freeze MobileNetV2 parameters if specified
        if freeze_mobilenet:
            for param in self.mobilenet.parameters():
                param.requires_grad = False
        
        # Final feature dimension after MobileNetV2
        mobilenet_output_dim = 1280  # MobileNetV2 final feature dimension
        
        # Linear projection to desired output feature size
        self.projector = nn.Sequential(
            nn.Linear(mobilenet_output_dim, output_features),
            nn.BatchNorm1d(output_features),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        # MobileNetV2 expects 3 channels, but input might be 1 or 3.
        # If input_channels is 1, we need to convert to 3 channels.
        if x.size(1) == 1:
            # Convert grayscale to RGB
            x = x.repeat(1, 3, 1, 1)
        features = self.mobilenet(x)
        # features should be [batch, 1280]
        return self.projector(features)

class MobileNetV3LitePreprocessor(nn.Module):
    """
    Preprocessing module using MobileNetV3 Lite to convert image features to format suitable for KAN.
    Leverages pretrained MobileNetV3 Lite for efficient feature extraction.
    """
    def __init__(self, output_features=48,  
                 pretrained=True, freeze_mobilenet=True):
        super(MobileNetV3LitePreprocessor, self).__init__()
        
        # Load pretrained MobileNetV3 model
        # self.mobilenet = torchvision.models.mobilenet_v2(pretrained=pretrained)        
        self.mobilenet = torchvision.models.mobilenet_v3_small(pretrained=pretrained)
        self.mobilenet.classifier = nn.Sequential()  # Rimuove il classificatore

        # Freeze MobileNetV3 parameters if specified
        if freeze_mobilenet:
            for param in self.mobilenet.parameters():
                param.requires_grad = False
        
        # Final feature dimension after MobileNetV3
        mobilenet_output_dim = 576  # MobileNetV3 Lite final feature dimension
        
        # Linear projection to desired output feature size
        self.projector = nn.Sequential(
            nn.Linear(mobilenet_output_dim, output_features),
            nn.BatchNorm1d(output_features),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        # MobileNetV3 expects 3 channels, but input might be 1 or 3.
        # If input_channels is 1, we need to convert to 3 channels.
        if x.size(1) == 1:
            # Convert grayscale to RGB
            x = x.repeat(1, 3, 1, 1)
        features = self.mobilenet(x)
        # features should be [batch, 1280]
        return self.projector(features)

class QuantizableSqueezeExcitation(SqueezeExcitation):
    """
    Wrapper del modulo SE per inserire DQ/Q attorno alle operazioni non supportate 
    dalla quantizzazione per evitare l'errore 'empty_strided'.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Aggiungiamo gli Stub che non vengono salvati come parametri, 
        # ma sono moduli necessari per la corretta gestione del flusso.
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()

    def forward(self, x):
        # 1. Dequantizza l'input del blocco SE (da qint8 a FP32)
        x = self.dequant(x) 
        
        # 2. Esegui la logica SE in FP32 (qui avviene l'operazione problematica)
        x = super().forward(x)
        
        # 3. Riquantizza l'output del blocco SE (da FP32 a qint8)
        x = self.quant(x)
        return x
    
class MobileNetV3LitePreprocessorQuantized(nn.Module):
    """
    Preprocessing module using MobileNetV3 Lite to convert image features to format suitable for KAN.
    Leverages pretrained MobileNetV3 Lite for efficient feature extraction.
    """
    def __init__(self, output_features=48,  
                 pretrained=True, freeze_mobilenet=True):
        super(MobileNetV3LitePreprocessorQuantized, self).__init__()
        
        # Load pretrained MobileNetV3 model
        # self.mobilenet = torchvision.models.mobilenet_v2(pretrained=pretrained)        
        self.mobilenet = torchvision.models.mobilenet_v3_small(weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.mobilenet.classifier = nn.Sequential()  # Rimuove il classificatore

        # Strato di dequantizzazione per l'interfaccia ibrida
        self.dequant = torch.quantization.DeQuantStub()

        # Final feature dimension after MobileNetV3
        mobilenet_output_dim = 576  # MobileNetV3 Lite final feature dimension
        
        # Linear projection to desired output feature size
        self.projector = nn.Sequential(
            nn.Linear(mobilenet_output_dim, output_features),
            nn.BatchNorm1d(output_features),
            nn.ReLU(inplace=True)
        )
        
        
    def forward(self, x):
        # MobileNetV3 expects 3 channels, but input might be 1 or 3.
        # If input_channels is 1, we need to convert to 3 channels.
        if x.size(1) == 1:
            # Convert grayscale to RGB
            x = x.repeat(1, 3, 1, 1)
        features = self.mobilenet(x)
        # features should be [batch, 1280]
        return self.projector(features)
    

    def quantize_mobilenet(self, calibration_dataloader: torch.utils.data.DataLoader = None, load_only: bool = False):
        """
        Esegue la Quantizzazione Statica (PTQ) su self.mobilenet, 
        sostituendolo con una versione qint8 calibrata.
        
        Richiede un DataLoader di calibrazione.
        """
        
        # Controlla se è già stato quantizzato per evitare di farlo due volte
        if hasattr(self, '_mobilenet_is_quantized') and self._mobilenet_is_quantized:
            print("⚠️ self.mobilenet è già quantizzato.")
            return

        if not load_only and not calibration_dataloader:
            raise ValueError("È richiesto un DataLoader di calibrazione per la PTQ completa.")            
        
        self._replace_se_blocks(self.mobilenet)

        print("Inizio PTQ Statica per self.mobilenet...")
        self.eval() # Imposta l'intero modello in modalità eval

        # --- 1. Fusione Manuale (Passaggio Critico) ---
        # Applica la fusione direttamente all'attributo FP32
        self._fuse_mobilenet_manual(self.mobilenet)

        # --- 2. Preparazione (Wrapper) ---
        # Avvolgiamo self.mobilenet in un nn.Sequential che include 
        # gli Stub. Questo modulo wrapper sostituirà self.mobilenet.
        # Mantiene un'interfaccia FP32 -> qint8 -> FP32.
        
        mobilenet_wrapper = nn.Sequential(
            torch.quantization.QuantStub(),  # Da FP32 a qint8
            self.mobilenet,                  # Il modello fuso
            torch.quantization.DeQuantStub() # Da qint8 a FP32
        )
        
        mobilenet_wrapper.eval()
        
        # Configura per la quantizzazione qint8 (fbgemm per CPU x86)
        #mobilenet_wrapper.qconfig = torch.quantization.get_default_qconfig('qnnpack')
        mobilenet_wrapper.qconfig = torch.quantization.get_default_qconfig('fbgemm')
        
        if not load_only:
            # Inserisce gli osservatori
            torch.quantization.prepare(mobilenet_wrapper, inplace=True)

            # --- 3. Calibrazione ---
            print("Inizio Calibrazione...")
            with torch.no_grad():            
                for i, (inputs, _) in enumerate(calibration_dataloader):
                    print(".", end="", flush=True)
                    # Assumiamo che il dataloader fornisca l'input (ignora le etichette)
                    input_tensor = inputs[0] if isinstance(inputs, (tuple, list)) else inputs
                    mobilenet_wrapper(input_tensor)
                    if i >= 100:  # usa solo i primi 100 batch
                        break    

            print("✅ Calibrazione completata.")

            # --- 4. Conversione e Sostituzione ---
            # Converti il wrapper (e il mobilenet interno) in qint8
            torch.quantization.convert(mobilenet_wrapper, inplace=True)
        
            print("🚀 self.mobilenet convertito in qint8 (PTQ) e congelato.")
        else:
            torch.quantization.prepare(mobilenet_wrapper, inplace=True)
            torch.quantization.convert(mobilenet_wrapper, inplace=True)
            print("🚀 self.mobilenet convertito in qint8 (PTQ) senza pesi")

        # Sostituisci l'attributo FP32 con il nuovo wrapper quantizzato
        self.mobilenet = mobilenet_wrapper
        self._mobilenet_is_quantized = True # Imposta un flag
        
        # --- 5. Congelamento ---
        # Congela i parametri del modulo appena quantizzato
        for param in self.mobilenet.parameters():
            param.requires_grad = False

        if load_only:
            print("Struttura quantizzata PTQ ricreata, pronta per caricare i pesi.")    
        

    def _fuse_mobilenet_manual(self, model: nn.Module) -> None:
        """
        Metodo helper per la fusione manuale di MobileNetV3 Small standard.
        Cerca tutti i blocchi ConvBNActivation e li fonde.
        """
        print("Inizio fusione manuale (necessaria per PTQ)...")
        
        # Naviga ricorsivamente nei moduli del modello
        for module in model.modules():
            # Cerca il blocco 'ConvNormActivation' specifico di torchvision
            if type(module) is ConvNormActivation:
                # ConvNormActivation è un nn.Sequential("0": Conv, "1": BN, "2": Activation)

                # Fonde sempre Conv e BN
                modules_to_fuse = ['0', '1']
                
                # Se l'attivazione è una ReLU, fonde anche quella (Conv+BN+ReLU)
                if len(module) == 3 and type(module[2]) is nn.ReLU:
                    modules_to_fuse.append('2')
                
                # Applica la fusione
                torch.quantization.fuse_modules(module, modules_to_fuse, inplace=True)
                
        print("✅ Fusione manuale completata.")

    def _replace_se_blocks(self, module):
        """
        Sostituisce ricorsivamente i moduli SqueezeExcitation (SE) con la versione QuantizableSE.
        Utilizza la tecnica del modulo genitore con named_modules() per una navigazione sicura.
        
        Il modulo 'self' è il Preprocessor (il contenitore di self.mobilenet).
        Il modulo 'module' inizialmente è self.mobilenet.
        """
        
        # 1. Iterazione sicura su tutti i sottomoduli
        for name, child in module.named_modules():
            
            # Ignora il modulo radice ('')
            if not name:
                continue
            
            # 2. Trovato l'SE originale e non ancora sostituito
            if isinstance(child, SqueezeExcitation) and not isinstance(child, QuantizableSqueezeExcitation):
                
                print(f"Sostituzione SE trovata in {name}")
                
                scale_activation_class = type(child.scale_activation)

                # --- CORREZIONE CRITICA: Estrazione parametri da Conv2d ---
                input_c = child.fc1.in_channels
                squeeze_c = child.fc1.out_channels

                new_se = QuantizableSqueezeExcitation(
                    input_channels=input_c,
                    squeeze_channels=squeeze_c,
                    scale_activation=scale_activation_class
                )
                
                # Copia i pesi
                new_se.fc1.load_state_dict(child.fc1.state_dict())
                new_se.fc2.load_state_dict(child.fc2.state_dict())
                
                # 3. Sostituzione tramite il modulo genitore
                
                # Trova il modulo genitore (es: InvertedResidual)
                parts = name.rsplit('.', 1)
                parent_name, child_name = parts[0], parts[1]
                
                parent_module = module
                for part in parent_name.split('.'):
                    parent_module = getattr(parent_module, part)
                
                # Sostituisci il modulo nel genitore
                setattr(parent_module, child_name, new_se)
                
                print(f"✅ Sostituito {name}.")

"""
class ImagePreprocessor(nn.Module):
    ""
    Preprocessing module to convert image features to format suitable for KAN.
    Uses lightweight convolutional layers to extract features while keeping parameters low.
    ""
    def __init__(self, input_channels=3, output_features=48, img_size=128, 
                 conv_channels=[16, 32, 64], kernel_size=3, pool_kernel_size=2,
                 final_pool_size=4, use_batch_norm=True, dropout_rate=0.1,
                 stochastic_depth_rate=0.0):
        super(ImagePreprocessor, self).__init__()
        
        self.conv_layers = nn.ModuleList()
        in_channels = input_channels
        num_blocks = len(conv_channels)
        
        # Create convolutional layers dynamically based on config
        for i, out_channels in enumerate(conv_channels):
            # Calculate current stochastic depth probability
            # Linearly increase probability from 0 -> stochastic_depth_rate
            curr_stochastic_depth_prob = stochastic_depth_rate * i / (num_blocks - 1) if num_blocks > 1 else 0
            
            conv_block = []
            # Convolution
            conv_block.append(nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, 
                                        stride=1, padding=kernel_size//2))
            
            # Normalization
            if use_batch_norm:
                conv_block.append(nn.BatchNorm2d(out_channels))
            
            # Activation
            conv_block.append(nn.ReLU(inplace=True))
            
            # Dropout for regularization
            if dropout_rate > 0:
                conv_block.append(nn.Dropout2d(dropout_rate))
            
            # Pooling
            conv_block.append(nn.MaxPool2d(kernel_size=pool_kernel_size, stride=2))
            
            # Stochastic depth
            if stochastic_depth_rate > 0 and i < num_blocks - 1:  # No stochastic depth for last layer
                conv_block.append(StochasticDepth(curr_stochastic_depth_prob))
            
            self.conv_layers.append(nn.Sequential(*conv_block))
            in_channels = out_channels
        
        # Final pooling
        self.final_pool = nn.AdaptiveAvgPool2d((final_pool_size, final_pool_size))
        
        # Calculate feature size after convolutions and pooling
        self.feature_size = conv_channels[-1] * final_pool_size * final_pool_size
        
        # Linear projection to desired output feature size
        self.projection = nn.Sequential(
            nn.Linear(self.feature_size, output_features),
            nn.BatchNorm1d(output_features) if use_batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
        )
        
    def forward(self, x):
        # Apply each convolutional block
        for conv_block in self.conv_layers:
            x = conv_block(x)
        
        # Apply final pooling
        x = self.final_pool(x)
        
        # Flatten and project
        x = x.view(-1, self.feature_size)
        x = self.projection(x)
        
        return x
"""

class RegularizedKAN(nn.Module):
    """
    A wrapper around the KAN class that adds regularization techniques
    like dropout and activation regularization.
    """
    def __init__(self, width, grid=4, degree=3, 
                 dropout_rate=0.0, use_batchnorm=False, activation_l1=0.0, seed=42):
        super(RegularizedKAN, self).__init__()
        
        self.kan = KAN(width=width, grid=grid, k=degree, seed=seed)
        self.dropout_rate = dropout_rate
        self.use_batchnorm = use_batchnorm
        self.activation_l1 = activation_l1
        self.n_layers = len(width) - 1  # Number of KAN layers
        
        # Create batch norm layers if requested
        if use_batchnorm:
            self.bn_layers = nn.ModuleList([
                nn.BatchNorm1d(width[i+1]) for i in range(len(width)-2)
            ])
        
        # Store activations for regularization if needed
        self.activations = []
        
    def forward(self, x):
        # Reset activations
        self.activations = []
        
        # Forward pass through KAN with regularization
        # Store the input for activation regularization if needed
        if self.activation_l1 > 0 and self.training:
            self.activations.append(x)
        
        # Process through KAN
        x = self.kan(x)
        
        # Add output to activations
        if self.activation_l1 > 0 and self.training:
            self.activations.append(x)
        
        return x
    
    def get_activation_regularization(self):
        """Calculate L1 regularization on activations (sparsity)"""
        if self.activation_l1 <= 0 or not self.activations:
            return 0.0
        
        # Apply L1 regularization to all activations except output
        reg_loss = 0.0
        for act in self.activations[:-1]:  # Exclude output layer
            reg_loss += torch.mean(torch.abs(act)) * self.activation_l1
        
        return reg_loss
    
    def plot_groups(self, save_dir='figures'):
        """Visualize KAN splines and save to directory"""
        try:
            self.kan.plot_groups(save_dir=save_dir)
        except AttributeError:
            print("KAN implementation doesn't support plot_groups. Using available visualization...")
            try:
                self.kan.plot(save_dir=save_dir)
            except AttributeError:
                print("KAN visualization methods not available in this implementation.")


class KANImageClassifier(nn.Module):
    """
    KAN-based image classifier optimized for resource-constrained IoT devices.
    Combines convolutional feature extraction with KAN for efficient processing.
    Includes regularization techniques to prevent overfitting.
    """
    def __init__(self, input_channels=3, img_size=224, num_classes=2, feature_dim=48, 
                 kan_hidden_dims=[24, 12], kan_grid=4, kan_degree=3, conv_channels=[16, 32, 64],
                 use_batch_norm=True, dropout_rate=0.1, activation_l1=0.0, 
                 stochastic_depth_rate=0.0, seed=42):
        super(KANImageClassifier, self).__init__()
        
        self.input_channels = input_channels
        self.img_size = img_size
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        
        # Image preprocessing network
        #self.preprocessor = ImagePreprocessor(
        #    input_channels=input_channels,
        #    output_features=feature_dim,
        #    img_size=img_size,
        #    conv_channels=conv_channels,
        #    use_batch_norm=use_batch_norm,
        #    dropout_rate=dropout_rate,
        #    stochastic_depth_rate=stochastic_depth_rate
        #)
        #         

        # Image preprocessing network
        # Image dimension is fixed to 224x224 for MobileNetV2
        # If input_channels is not 3, we handle it in forward
        # Structure is fixed due to pretrained model
        # Adaptation layer to project to feature_dim is needed to be trained
        
        #self.preprocessor = MobileNetV2Preprocessor(
        #    output_features=feature_dim,
        #)
        #self.preprocessor = MobileNetV3LitePreprocessor(
        #    output_features=feature_dim,
        #)
        self.preprocessor = MobileNetV3LitePreprocessorQuantized(
            output_features=feature_dim
        )

        # KAN network for classification with regularization
        kan_width = [feature_dim] + kan_hidden_dims + [num_classes]
        self.kan = RegularizedKAN(
            width=kan_width,
            grid=kan_grid,
            degree=kan_degree,
            dropout_rate=dropout_rate,
            use_batchnorm=use_batch_norm,
            activation_l1=activation_l1,
            seed=seed
        )
        
    def forward(self, x):
        # Preprocess image to extract features
        features = self.preprocessor(x)
        
        # Process features through KAN
        output = self.kan(features)
        
        return output
    
    def get_model_size(self):
        """Calculate model size in MB"""
        # Total model size
        param_size = 0
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        
        # CNN preprocessor size
        cnn_size = 0
        for param in self.preprocessor.parameters():
            cnn_size += param.nelement() * param.element_size()
        
        # KAN size
        kan_size = 0
        for param in self.kan.parameters():
            kan_size += param.nelement() * param.element_size()
        
        total_mb = param_size / (1024 * 1024)
        cnn_mb = cnn_size / (1024 * 1024)
        kan_mb = kan_size / (1024 * 1024)
        
        return total_mb
    
    def get_parameter_count(self):
        """Return total and trainable parameter counts"""
        # Total parameters
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # CNN preprocessor parameters
        cnn_params = sum(p.numel() for p in self.preprocessor.parameters())
        cnn_trainable = sum(p.numel() for p in self.preprocessor.parameters() if p.requires_grad)
        
        # KAN parameters
        kan_params = sum(p.numel() for p in self.kan.parameters())
        kan_trainable = sum(p.numel() for p in self.kan.parameters() if p.requires_grad)
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'cnn': cnn_params,
            'kan': kan_params
        }
    
    def get_activation_regularization(self):
        """Get activation regularization from KAN"""
        return self.kan.get_activation_regularization()
    
    def visualize_splines(self, save_dir='figures'):
        """Visualize KAN splines and save to directory"""
        self.kan.plot_groups(save_dir=save_dir)