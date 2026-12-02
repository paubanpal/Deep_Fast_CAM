import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
import torch.nn.init as init
import util
import zern
import kl_modes
from einops import rearrange, repeat
import torch.nn.functional as F
import tifffile as tiff
import json
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')  # Headless backend for HPC clusters
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF
import random

def kaiming_init(m):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        init.kaiming_normal_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        m.weight.data.fill_(1)
        if m.bias is not None:
            m.bias.data.fill_(0)

class ConvBlock(nn.Module):
    def __init__(self, inplanes, outplanes, kernel_size=3, stride=1, bn=True, activation=True):
        super(ConvBlock, self).__init__()

        self.use_bn = bn
        self.use_activation = activation

        self.conv = nn.Conv2d(inplanes, outplanes, kernel_size=kernel_size, stride=stride, bias=not bn)
        self.reflection = nn.ReflectionPad2d(kernel_size // 2)

        if self.use_bn:
            # En pre-activación, la normalización actúa sobre los canales de entrada ('inplanes')
            self.bn = nn.InstanceNorm2d(inplanes, affine=True)

        if self.use_activation:
            self.elu = nn.ELU(inplace=False)

    def forward(self, x):
        out = x
        if self.use_bn:
            out = self.bn(out)
            if self.use_activation:
                out = self.elu(out)
        elif self.use_activation:
            out = self.elu(out)

        out = self.reflection(out)
        out = self.conv(out)

        return out
    
class CNN(nn.Module):
    def __init__(self, n, n_lstm):
        super().__init__()

        self.n_lstm = n_lstm

        # Entrada de 1 canal: Fase únicamente
        self.A01 = ConvBlock(1, n, kernel_size=9, bn=False, activation=False)

        self.C01 = ConvBlock(n, n, kernel_size=7, stride=2)
        self.C02 = ConvBlock(n, n, kernel_size=7)
        self.C03 = ConvBlock(n, n, kernel_size=7)
        self.C04 = ConvBlock(n, n, kernel_size=7)

        self.C11 = ConvBlock(n, n, kernel_size=5, stride=2)
        self.C12 = ConvBlock(n, n, kernel_size=5)
        self.C13 = ConvBlock(n, n, kernel_size=5)
        self.C14 = ConvBlock(n, n, kernel_size=5)

        self.C21 = ConvBlock(n, n, kernel_size=3, stride=2)
        self.C22 = ConvBlock(n, n, kernel_size=3)
        self.C23 = ConvBlock(n, n, kernel_size=3)
        self.C24 = ConvBlock(n, n, kernel_size=3)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.C41 = nn.Conv2d(n, self.n_lstm, kernel_size=1, stride=1)

    def weights_init(self):
        for module in self.modules():
            kaiming_init(module)

    def forward(self, images):
        if images.dim() == 5:
            B, Nf, C, H, W = images.shape
            tmp = images.view(B * Nf, C, H, W)
        elif images.dim() == 4:
            tmp = images
            B, Nf = images.shape[0], 1
        else:
            raise ValueError(f"Dimensión de entrada no soportada: {images.dim()}")

        A01 = self.A01(tmp)

        C01 = self.C01(A01)
        C02 = self.C02(C01)
        C03 = self.C03(C02)
        C04 = C01 + self.C04(C03)

        C11 = self.C11(C04)
        C12 = self.C12(C11)
        C13 = self.C13(C12)
        C14 = C11 + self.C14(C13)

        C21 = self.C21(C14)
        C22 = self.C22(C21)
        C23 = self.C23(C22)
        C24 = C21 + self.C24(C23)

        out = self.global_pool(C24)
        out = self.C41(out)

        out = torch.flatten(out, start_dim=1)
        out = out.view(B, Nf, self.n_lstm)

        return out
    
class LSTM(nn.Module):
    def __init__(self, n_modes, n_lstm):
        super().__init__()

        self.n_modes = n_modes
        self.n_lstm = n_lstm
        
        self.C42 = nn.Linear(2*self.n_lstm, self.n_lstm)
        self.C43 = nn.Linear(self.n_lstm, n_modes)
        
        self.elu = nn.ELU()

        self.lstm = nn.LSTM(self.n_lstm, self.n_lstm, batch_first=True, bidirectional=True, dropout=0.0)

    def weights_init(self):
        for module in self.modules():
            kaiming_init(module)

        #nn.init.normal_(self.C43.weight, std=1e-3)
        if self.C43.bias is not None:
            nn.init.zeros_(self.C43.bias)

    def forward(self, latent_features, lengths=None):
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                latent_features, lengths.to(dtype=torch.int64, device='cpu'), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        else:
            out, _ = self.lstm(latent_features)

        out = out.reshape(-1, 2 * self.n_lstm)
        out = self.elu(self.C42(out))
        out = self.C43(out)
        return out

class Network(nn.Module):
    def __init__(self, device='cpu', n_modes=44, n_frames=50, pixel_size=0.042, 
                 telescope_diameter=150.0, central_obscuration=0.0, wavelength=8000.0, basis_for_wavefront='zernike', npix_image=128):
        
        super().__init__()

        self.n_modes = n_modes
        self.n_frames = n_frames
        self.pixel_size = pixel_size
        self.telescope_diameter = telescope_diameter
        self.central_obscuration = central_obscuration
        self.wavelength = wavelength
        self.npix_image = npix_image
        self.basis_for_wavefront = basis_for_wavefront
        self.device = device
        self.current_config = None

        print(f"Wavelength : {self.wavelength} A")
        print(f"Diameter : {self.telescope_diameter} cm")
        print(f"Central obscuration : {self.central_obscuration} cm")
        print(f"Pixel size : {self.pixel_size} arcsec")

        self.overfill = util.psf_scale(self.wavelength, self.telescope_diameter, self.pixel_size)                
        if (self.overfill < 1.0):
            raise Exception(f"The pixel size is not small enough to model a telescope with D={self.telescope_diameter} cm")
            
        pupil = util.aperture(npix=self.npix_image, cent_obs = self.central_obscuration / self.telescope_diameter / self.overfill, spider=0, overfill=self.overfill)
        pupil = torch.tensor(pupil.astype('float32'))
            
        # Leave buffer initialization deferred to update_telescope_basis()
        self.pupil = None
        self.basis = None
        self.zeros = None
        self.basis_cache = {}

        self.cnn = CNN(n=16, n_lstm=256)
        self.cnn.weights_init()

        self.lstm = LSTM(n_modes=self.n_modes, n_lstm=256)
        self.lstm.weights_init()

    def update_telescope_basis(self, pixel_size, telescope_diameter, central_obscuration, wavelength, npix_image):
        # Initialize cache on the module if it doesn't exist yet
        if not hasattr(self, 'basis_cache'):
            self.basis_cache = {}

        # Insert at the beginning of update_telescope_basis:
        if len(self.basis_cache) > 20:
            self.basis_cache.clear()
            torch.cuda.empty_cache()

        # Round floating point values slightly to prevent tiny float rounding errors from missing the cache
        pixel_size_key = round(float(pixel_size), 6)
    
        config_key = (pixel_size_key, telescope_diameter, central_obscuration, wavelength, int(npix_image))
    
        if getattr(self, 'current_config', None) == config_key:
            return  # Already configured for this exact state on the current step

        self.pixel_size = pixel_size
        self.telescope_diameter = telescope_diameter
        self.central_obscuration = central_obscuration
        self.wavelength = wavelength
        self.npix_image = int(npix_image)
        self.current_config = config_key

        # Check if we already computed and cached this exact configuration earlier
        if config_key in self.basis_cache:
            cached_pupil, cached_basis, cached_zeros = self.basis_cache[config_key]
            self.pupil = cached_pupil.to(self.device)
            self.basis = cached_basis.to(self.device)
            self.zeros = cached_zeros.to(self.device)
            return

        # --- Compute from scratch only if NOT in cache ---
        self.overfill = util.psf_scale(self.wavelength, self.telescope_diameter, self.pixel_size)                
        if self.overfill < 1.0:
            raise Exception(f"Pixel size {self.pixel_size} arcsec is not small enough to model D={self.telescope_diameter} cm")
        
        pupil = util.aperture(npix=self.npix_image, cent_obs=self.central_obscuration / self.telescope_diameter / self.overfill, spider=0, overfill=self.overfill)
        pupil = torch.tensor(pupil.astype('float32'), device=self.device)
        
        if self.basis_for_wavefront == 'zernike':
            Z_machine = zern.ZernikeNaive(mask=[])
            x = np.linspace(-1, 1, self.npix_image)
            xx, yy = np.meshgrid(x, x)
            rho = self.overfill * np.sqrt(xx ** 2 + yy ** 2)
            theta = np.arctan2(yy, xx)
            aperture_mask = rho <= 1.0

            basis = np.zeros((self.n_modes, self.npix_image, self.npix_image))
            for j in range(self.n_modes):
                n, m = zern.zernIndex(j+2)
                Z = Z_machine.Z_nm(n, m, rho, theta, True, 'Jacobi')
                basis[j,:,:] = Z * aperture_mask

        elif self.basis_for_wavefront == 'kl':
            kl = kl_modes.KL()
            basis = kl.precalculate_covariance(npix_image=self.npix_image, n_modes_max=self.n_modes, first_noll=1, overfill=self.overfill)

        zeros = torch.zeros((self.npix_image, self.npix_image, 1), dtype=torch.float32, device=self.device)
        basis_tensor = torch.tensor(basis.astype('float32'), device=self.device)

        # Store tensors in dictionary cache
        self.basis_cache[config_key] = (pupil, basis_tensor, zeros)

        # Assign active PyTorch buffers
        self.pupil = pupil
        self.basis = basis_tensor
        self.zeros = zeros

    def compute_psfs(self, coeff):
        wavefront = torch.einsum('ij,jkl->ikl', coeff, self.basis)
        phase = self.pupil[None, :, :] * torch.exp(1j * wavefront)

        ft = torch.fft.fft2(phase, norm="ortho")
        psf = (torch.conj(ft) * ft).real
        # psf_sum = torch.clamp(torch.sum(psf, [-1, -2], keepdim=True), min=1e-8)
        psf_sum = torch.sum(psf, [-1, -2], keepdim=True) + 1e-8
        psf_norm = psf / psf_sum
        otf = torch.fft.fft2(psf_norm, norm="ortho")

        return psf, otf, wavefront

    def loss_and_wiener_filter(self, im_ft, psf_ft, variance, lengths=None):
        if lengths is not None:
            Nf = psf_ft.shape[1]
            lengths_dev = lengths.to(psf_ft.device)
            mask = (torch.arange(Nf, device=psf_ft.device)[None, :] < lengths_dev[:, None])[:, :, None, None]
            psf_ft = psf_ft * mask
            im_ft = im_ft * mask

        S_star_D = torch.conj(psf_ft) * im_ft
        D_star_S = torch.conj(im_ft) * psf_ft
        modulus_S = torch.conj(psf_ft) * psf_ft
        modulus_D = torch.conj(im_ft) * im_ft
        
        sum_D_star_S = torch.sum(D_star_S, dim=1)
        modulus_D_star_S = torch.conj(sum_D_star_S) * sum_D_star_S

        denominator = torch.sum(modulus_S, dim=1)
        numerator = torch.sum(S_star_D, dim=1)

        tmp = torch.sum(modulus_D, dim=1)
        #loss = tmp - modulus_D_star_S / torch.clamp(variance[:, None, None] + denominator, min=1e-8)
        # Extract real components and safely clamp the real denominator
        
        # denom_real = (variance[:, None, None] + denominator).real
        # denom_safe = torch.clamp(denom_real, min=1e-8)
        # loss = tmp.real - (modulus_D_star_S.real / denom_safe)

        # Use explicit epsilon addition instead of hard clamping
        eps = 1e-6
        denom_safe = denominator.real + variance[:, None, None] + eps
        loss = tmp.real - (modulus_D_star_S.real / denom_safe)

        if lengths is not None:
            total_valid_frames = torch.sum(lengths_dev)
            loss_mn = (torch.sum(loss.real) / total_valid_frames)
        else:
            loss_mn = torch.mean(loss.real)

        return numerator, denominator, loss_mn

    def forward(self, images, images_ft, variance, lengths=None):
        B, Nf = images.shape[0], images.shape[1]

        latent_features = self.cnn(images)
        coeff = self.lstm(latent_features, lengths=lengths)

        tmp = rearrange(coeff, '(b f) m -> b f m', f=Nf, m=self.n_modes)

        if lengths is not None:
            lengths_dev = lengths.to(images.device)
            mask = torch.arange(Nf, device=images.device)[None, :] < lengths_dev[:, None]
            mask_expanded = mask.unsqueeze(-1)

            sum_coeff = torch.sum(tmp * mask_expanded, dim=1)
            avg = sum_coeff / lengths_dev[:, None]
        else:
            avg = torch.mean(tmp, dim=1)

        mask_tt = torch.zeros_like(avg)
        mask_tt[:, :2] = 1.0
        avg = avg * mask_tt

        avg = repeat(avg, 'b m -> b f m', f=Nf)
        avg = rearrange(avg, 'b f m -> (b f) m')

        coeff_corrected = coeff - avg
        psf, psf_ft, wavefront = self.compute_psfs(coeff_corrected)
        psf_ft = rearrange(psf_ft, '(b f) x y -> b f x y', f=Nf)

        numerator, denominator, loss = self.loss_and_wiener_filter(images_ft, psf_ft, variance, lengths=lengths)
        
        return coeff_corrected, numerator, denominator, psf, psf_ft, loss, wavefront

class DynamicStackDataset(Dataset):
    """
    Carga stacks emparejados de Módulo y Fase especificados en mapping.json dentro de root_dir.
    Estructura JSON soportada: "magnitud.tif": "fase.tif"
    """
    def __init__(self, root_dir: str | Path, crop_dim: int | None = None, seed: int = 42):
        self.root_path = Path(root_dir)
        self.crop_dim = crop_dim
        
        fft_map = {}
        mapping_path = self.root_path / "mapping.json"
        if mapping_path.exists():
            with open(mapping_path, "r", encoding="utf-8") as f:
                fft_map = json.load(f)
            print(f"[INFO] Se cargó mapping.json con {len(fft_map)} telescopios mapeados.")
        else:
            print(f"Warning: mapping.json no encontrado en {self.root_path}.")

        telescope_samples = {}
        for tel_dir in sorted(self.root_path.iterdir()):
            if not tel_dir.is_dir():
                continue
                
            config_path = tel_dir / "config.json"
            if not config_path.exists():
                print(f"Warning: Skipping {tel_dir.name} because config.json was not found.")
                continue
                
            with open(config_path, "r", encoding="utf-8") as f:
                tel_config = json.load(f)
                
            tel_fft_map = fft_map.get(tel_dir.name, {})
            telescope_samples[tel_dir.name] = []

            # Mapeo directo: Clave = Magnitud/Módulo | Valor = Fase
            for module_file, phase_file in tel_fft_map.items():
                module_path = tel_dir / module_file
                phase_path = tel_dir / phase_file

                if not module_path.exists():
                    print(f"Warning: No existe el archivo de módulo: {module_path}. Omitiendo.")
                    continue
                if not phase_path.exists():
                    print(f"Warning: No existe el archivo de fase: {phase_path}. Omitiendo.")
                    continue

                try:
                    with tiff.TiffFile(module_path) as tf:
                        total_frames = len(tf.pages)
                except Exception as e:
                    print(f"[ERROR] Fallo al leer {module_path.name}: {e}")
                    continue

                telescope_samples[tel_dir.name].append({
                    "module_path": module_path,
                    "phase_path": phase_path,
                    "config": tel_config,
                    "n_frames": total_frames,
                    "filename": module_file,
                    "tel_dir_name": tel_dir.name
                })

        self.train_samples = []
        self.val_samples = []
        self.test_samples = []

        # Split 1 val and 1 test stack from EACH telescope, prioritizing the shortest stacks
        for tel_name, samples in telescope_samples.items():
            if len(samples) < 3:
                print(f"Warning: Telescopio {tel_name} tiene menos de 3 stacks válidos.")
                continue
                
            # Sort ascending by frame count: shortest stacks selected for Val/Test
            sorted_samples = sorted(samples, key=lambda s: s["n_frames"])
            
            self.val_samples.append(sorted_samples[0])
            self.test_samples.append(sorted_samples[1])
            self.train_samples.extend(sorted_samples[2:])

        print(f"Discovered {sum(len(s) for s in telescope_samples.values())} stack files across telescope subdirectories.")
        print(f"Split -> Train: {len(self.train_samples)} | Val: {len(self.val_samples)} | Test: {len(self.test_samples)}")
        for vs in self.val_samples:
            print(f"  [Val Target] {vs['module_path'].name} | Total Frames: {vs['n_frames']}")

        if len(self.train_samples) == 0:
            raise RuntimeError("[ERROR CRÍTICO] La lista de muestras de entrenamiento está vacía. Revisa el mapping.json.")

    def sample_slice(self, sample_info: dict, n_frames: int = 50, start_idx: int | None = None):
        """
        Extracts a N-frame contiguous slice from a given sample dictionary.
        If start_idx is None, samples randomly (training).
        Pass start_idx=0 for deterministic validation from frame 0.
        """
        module_path: Path = sample_info["module_path"]
        phase_path: Path = sample_info["phase_path"]
        
        # Read complete stack array for both module and phase
        raw_module = tiff.imread(module_path).astype("float32")
        total_frames, H, W = raw_module.shape

        if total_frames < n_frames:
            raise ValueError(f"Stack {module_path.name} has only {total_frames} frames, but {n_frames} were requested.")

        max_start = total_frames - n_frames
        
        if start_idx is None:
            start_idx = random.randint(0, max_start)
        else:
            start_idx = min(start_idx, max_start)
        
        mod_slice = raw_module[start_idx : start_idx + n_frames]
        raw_phase = tiff.imread(phase_path)[start_idx : start_idx + n_frames].astype("float32")
        
        # Normalizar el flujo del Módulo de entrada dividiendo por su energía media
        mod_sum = np.sum(mod_slice, axis=(-2, -1), keepdims=True)
        mod_mean_flux = np.sum(mod_sum, axis=0, keepdims=True) / n_frames
        mod_slice = mod_slice / (mod_mean_flux + 1e-8)

        mod_tensor = torch.tensor(mod_slice, dtype=torch.float32)
        phase_tensor = torch.tensor(raw_phase, dtype=torch.float32)

        # Apply crop if necessary
        if self.crop_dim is not None and (H > self.crop_dim or W > self.crop_dim):
            start_h = (H - self.crop_dim) // 2
            start_w = (W - self.crop_dim) // 2
            mod_tensor = mod_tensor[:, start_h:start_h + self.crop_dim, start_w:start_w + self.crop_dim]
            phase_tensor = phase_tensor[:, start_h:start_h + self.crop_dim, start_w:start_w + self.crop_dim]
            target_dim = self.crop_dim
        else:
            target_dim = H

        # Tensor de entrada de 1 canal [Fase] -> Shape: (N_frames, 1, H, W)
        input_1ch = phase_tensor.unsqueeze(1)
        
        # Reconstrucción compleja aplicando ifftshift para deshacer la traslación de la componente DC al centro
        raw_complex = mod_tensor * torch.exp(1j * phase_tensor)
        fft_complex = torch.fft.ifftshift(raw_complex, dim=(-2, -1))

        active_config = sample_info["config"].copy()
        active_config["target_dim"] = target_dim

        return {
            "images": input_1ch,             # [N_frames, 1, H, W]
            "images_ft": fft_complex,        # [N_frames, H, W] (complejo)
            "config": active_config,
            "filename": sample_info["filename"],
            "tel_dir_name": sample_info.get("tel_dir_name", ""),
            "start_frame": start_idx
        }

class AugmentedDatasetWrapper:
    """
    Applies consistent spatial augmentations across all frames in a sampled sequence.
    """
    def __init__(self, zoom_prob: float = 0.0, zoom_range: tuple = (1.05, 1.25)):
        self.zoom_prob = zoom_prob
        self.zoom_range = zoom_range

    def augment(self, sample: dict) -> dict:
        images = sample["images"]  # Shape: (N_frames, 1, H, W)
        cfg = dict(sample["config"])
        
        N, C, H, W = images.shape
        
        angle = random.choice([0, 90, 180, 270])
        do_hflip = random.random() > 0.5
        do_vflip = random.random() > 0.5

        is_128 = (H == 128 and W == 128)
        zoom_factor = 1.0
        
        # Decide if we apply zoom (only eligible for 128x128 images)
        if is_128 and (random.random() < self.zoom_prob):
            zoom_factor = random.uniform(*self.zoom_range)

        augmented_frames = []
        for frame_1ch in images:
            # 1. Rotations & Flips
            if angle != 0:
                frame_1ch = TF.rotate(frame_1ch, angle)
            if do_hflip:
                frame_1ch = TF.hflip(frame_1ch)
            if do_vflip:
                frame_1ch = TF.vflip(frame_1ch)
                
            # 2. Conditional Resizing: ONLY if zoomed in
            if is_128 and zoom_factor > 1.0:
                intermediate_H = int(H * zoom_factor)
                intermediate_W = int(W * zoom_factor)
                zoomed = F.interpolate(
                    frame_1ch.unsqueeze(0), size=(intermediate_H, intermediate_W), 
                    mode='bilinear', align_corners=False
                )
                # Scale up to 256x256 to accommodate the zoomed-in ROI
                frame_1ch = F.interpolate(
                    zoomed, size=(256, 256), mode='bilinear', align_corners=False
                ).squeeze(0)

            augmented_frames.append(frame_1ch)

        sample["images"] = torch.stack(augmented_frames, dim=0)
        
        # Recalcular la FFT compleja tras las transformaciones aplicando ifftshift (asumiendo módulo uniforme o recuperado si procede)
        mod_aug = torch.ones_like(sample["images"][:, 0, :, :])
        phase_aug = sample["images"][:, 0, :, :]
        raw_complex_aug = mod_aug * torch.exp(1j * phase_aug)
        sample["images_ft"] = torch.fft.ifftshift(raw_complex_aug, dim=(-2, -1))

        # 3. Update configuration metadata ONLY when zoomed in
        if is_128 and zoom_factor > 1.0:
            total_scale_factor = 2.0 * zoom_factor
            cfg["pixel_size"] = cfg["pixel_size"] / total_scale_factor
            cfg["target_dim"] = 256

        sample["config"] = cfg
        return sample

def evaluate_reconstruction_and_modes(model_path, data_path, orig_data_path, save_dir, device='cuda'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Usando dispositivo: {device}")
    
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    orig_data_path = Path(orig_data_path)
    
    # 1. Cargar Dataset de Validación
    print("[INFO] Cargando dataset de validación...")
    dataset = DynamicStackDataset(root_dir=data_path, seed=42)
    val_sample_info = dataset.val_samples[0]
    print(f"[INFO] Stack seleccionado: {val_sample_info['module_path'].name}")
    
    val_sample = dataset.sample_slice(val_sample_info, n_frames=50, start_idx=0)
    images_1ch = val_sample["images"].unsqueeze(0).to(device)     # [1, 50, 1, H, W]
    images_ft = val_sample["images_ft"].unsqueeze(0).to(device)   # [1, 50, H, W]
    cfg = val_sample["config"]
    H, W = images_1ch.shape[-2], images_1ch.shape[-1]

    # 2. Inicializar y Cargar Modelo Entrenado
    print("[INFO] Cargando modelo y pesos...")
    model = Network(device=device, n_modes=119, n_frames=50, basis_for_wavefront='kl').to(device)
    checkpoint = torch.load(model_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    print("[INFO] Actualizando bases del telescopio...")
    model.update_telescope_basis(
        pixel_size=cfg["pixel_size"],
        telescope_diameter=cfg["telescope_diameter"],
        central_obscuration=cfg.get("central_obscuration", 0.0),
        wavelength=cfg["wavelength"],
        npix_image=H
    )

    # =========================================================================
    # AÑADIR AQUÍ: Diagnóstico de dimensiones y soporte de la pupila
    # =========================================================================
    n_pupil_pixels = (model.pupil > 0.5).sum().item()
    diametro_aprox_px = 2.0 * np.sqrt(n_pupil_pixels / np.pi)
    
    print(f"\n--> [PUPILA] Píxeles activos en la apertura: {n_pupil_pixels} / {H * W}")
    print(f"--> [PUPILA] Diámetro efectivo estimado: {diametro_aprox_px:.1f} píxeles (en malla de {H}x{W})")
    print(f"--> [PUPILA] Factor overfill aplicado: {model.overfill:.3f}\n")
    # =========================================================================

    # 3. Preprocesamiento e Inferencia
    print("[INFO] Ejecutando inferencia...")
    variance = torch.tensor([1e-3], dtype=torch.float32, device=device)
    lengths = torch.tensor([50], dtype=torch.int64, device=device)

    with torch.no_grad():
        coeff, num, den, psf, psf_ft, loss, wavefront = model(images_1ch, images_ft, variance, lengths=lengths)

    # =========================================================================
    # Test sintético con turbulencia alta (ahora 'coeff' ya existe)
    # =========================================================================
    coeff_turbulento = torch.randn_like(coeff) * 1.5 
    with torch.no_grad():
        psf_turb, _, _ = model.compute_psfs(coeff_turbulento)
    
    psf_turb_centered = torch.fft.fftshift(psf_turb[0], dim=(-2, -1)).cpu().numpy()
    
    # Zoom central de 128x128 píxeles en torno al centro geométrico (H//2, W//2)
    cy, cx = H // 2, W // 2
    box = 64
    psf_turb_crop = psf_turb_centered[cy - box : cy + box, cx - box : cx + box]
    
    plt.imsave(save_dir / "psf_sintetica_turbulenta_crop.png", psf_turb_crop, cmap='inferno')
    print(f"--> [TEST] Guardada PSF turbulenta sintética en: {save_dir / 'psf_sintetica_turbulenta_crop.png'}")
    # =========================================================================

    # =========================================================================
    # AÑADIR AQUÍ: Diagnóstico del RMS del frente de onda en la pupila
    # =========================================================================
    pupil_mask = (model.pupil > 0.5)
    rms_rad = torch.std(wavefront[0, pupil_mask]).item()
    print(f"--> [DIAGNÓSTICO] RMS del frente de onda en la pupila (frame 0): {rms_rad:.4f} rad")
    # =========================================================================

    # --- Guardar la PSF del primer fotograma (frame 0) ---
    print("[INFO] Extrayendo y guardando la PSF del primer fotograma...")

    # psf tiene shape (B * Nf, H, W) -> seleccionamos el fotograma 0
    psf_first_frame = psf[0]

    # Recentrar la componente DC al centro geométrico (deshacer convención FFT [0,0])
    psf_first_centered = torch.fft.fftshift(psf_first_frame, dim=(-2, -1)).cpu().numpy()

    # 1. Guardar en formato TIFF (32-bit float)
    first_psf_tiff_path = save_dir / "psf_frame_0.tiff"
    tiff.imwrite(first_psf_tiff_path, psf_first_centered.astype(np.float32))
    print(f"--> PSF (frame 0) guardada en TIFF: {first_psf_tiff_path}")

    # 2. Guardar en formato PNG lineal
    first_psf_png_path = save_dir / "psf_frame_0.png"
    plt.imsave(first_psf_png_path, psf_first_centered, cmap='viridis')
    print(f"--> PSF (frame 0) guardada en PNG lineal: {first_psf_png_path}")

    # 3. Guardar en formato PNG logarítmico (para visualizar los anillos de difracción / speckles débiles)
    first_psf_log_png_path = save_dir / "psf_frame_0_log.png"
    plt.imsave(first_psf_log_png_path, np.log10(psf_first_centered + 1e-6), cmap='inferno')
    print(f"--> PSF (frame 0) guardada en PNG logarítmico: {first_psf_log_png_path}")

    # =========================================================================
    # AÑADIR AQUÍ: Test escalando la fase por 2*pi
    # =========================================================================
    print("[INFO] Generando PSF con escalado 2*pi...")
    with torch.no_grad():
        psf_test, _, _ = model.compute_psfs(2 * np.pi * coeff)
    
    psf_test_centered = torch.fft.fftshift(psf_test[0], dim=(-2, -1)).cpu().numpy()
    
    # Guardar en lineal y logarítmico para inspeccionar
    plt.imsave(save_dir / "psf_frame_0_scaled_2pi.png", psf_test_centered, cmap='viridis')
    plt.imsave(save_dir / "psf_frame_0_scaled_2pi_log.png", np.log10(psf_test_centered + 1e-6), cmap='inferno')
    print(f"--> PSF escalada por 2*pi guardada en: {save_dir / 'psf_frame_0_scaled_2pi.png'}")
    # =========================================================================

    # --- TAREA 1: Reconstrucción del Objeto (Filtro de Wiener) y Búsqueda de Imagen Original ---
    print("[INFO] Generando gráfica y archivos del objeto reconstruido...")
    eps = 1e-6
    object_ft = num / (den.real + variance[:, None, None] + eps)
    
    # Inversa de Fourier y recentrado espacial de la componente DC al centro
    object_spatial_complex = torch.fft.ifft2(object_ft, norm="ortho")
    object_spatial_centered = torch.fft.fftshift(object_spatial_complex, dim=(-2, -1))
    object_reconstructed_raw = object_spatial_centered.real.squeeze().cpu().numpy()

    # Aplicar restricción física de no-negatividad (positividad)
    object_reconstructed = np.clip(object_reconstructed_raw, a_min=0, a_max=None)

    # Guardar objeto reconstruido por separado en TIFF (32-bit float)
    obj_tiff_path = save_dir / "reconstructed_object.tiff"
    tiff.imwrite(obj_tiff_path, object_reconstructed.astype(np.float32))
    print(f"--> Objeto reconstruido aislado guardado en TIFF exitosamente en: {obj_tiff_path}")

    # Guardar objeto reconstruido por separado en PNG
    obj_single_png_path = save_dir / "reconstructed_object.png"
    plt.imsave(obj_single_png_path, object_reconstructed, cmap='gray')
    print(f"--> Objeto reconstruido aislado guardado en PNG exitosamente en: {obj_single_png_path}")

    # Búsqueda del stack de imágenes originales correspondiente
    tel_name = val_sample_info["tel_dir_name"]
    mod_filename = val_sample_info["module_path"].name
    
    # Extraer identificador base del nombre (e.g. "CHR181", "wds15245", etc.)
    base_stem = mod_filename.split('_cropped')[0]
    
    orig_tel_dir = orig_data_path / tel_name
    matched_orig_path = None
    
    if orig_tel_dir.exists():
        for orig_file in sorted(orig_tel_dir.glob("*.tif*")):
            if base_stem in orig_file.name:
                matched_orig_path = orig_file
                break
                
    if matched_orig_path and matched_orig_path.exists():
        print(f"[INFO] Imagen original equivalente encontrada en: {matched_orig_path}")
        raw_orig_stack = tiff.imread(matched_orig_path)[:50].astype("float32")
        
        # Aplicar el mismo recorte central si la imagen original es más grande
        orig_H, orig_W = raw_orig_stack.shape[-2], raw_orig_stack.shape[-1]
        if orig_H > H or orig_W > W:
            start_h = (orig_H - H) // 2
            start_w = (orig_W - W) // 2
            raw_orig_stack = raw_orig_stack[:, start_h:start_h + H, start_w:start_w + W]
            
        degraded_mean = raw_orig_stack.mean(axis=0)
    else:
        print(f"[WARNING] No se encontró coincidencia directa para '{base_stem}' en {orig_tel_dir}. Usando ceros o referencia alternativa.")
        degraded_mean = np.zeros((H, W))

    # Guardar la imagen media de la entrada degradada por separado en TIFF (32-bit float)
    mean_tiff_path = save_dir / "degraded_mean_input.tiff"
    tiff.imwrite(mean_tiff_path, degraded_mean.astype(np.float32))
    print(f"--> Media de entrada degradada guardada en TIFF exitosamente en: {mean_tiff_path}")

    # Guardar la imagen media de la entrada degradada por separado en PNG
    mean_png_path = save_dir / "degraded_mean_input.png"
    plt.imsave(mean_png_path, degraded_mean, cmap='gray')
    print(f"--> Media de entrada degradada guardada en PNG exitosamente en: {mean_png_path}")

    # Extraer el primer fotograma original degradado si existe, o el primer frame de entrada
    if matched_orig_path and matched_orig_path.exists():
        first_input_display = raw_orig_stack[0]
        panel0_title = "Fotograma 0 Original Degradado"
    else:
        first_input_display = images_1ch[0, 0, 0, :, :].cpu().numpy()
        panel0_title = "Fotograma 0 (Fase de Entrada)"

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(first_input_display, cmap='gray')
    axes[0].set_title(panel0_title)
    axes[0].axis('off')

    axes[1].imshow(object_reconstructed, cmap='gray')
    axes[1].set_title("Objeto Reconstruido (Wiener)")
    axes[1].axis('off')

    im_psf = axes[2].imshow(np.log10(psf_first_centered + 1e-6), cmap='inferno')
    axes[2].set_title(r"PSF Frame 0 ($\log_{10}$)")
    axes[2].axis('off')
    fig.colorbar(im_psf, ax=axes[2], fraction=0.046, pad=0.04)

    plt.suptitle(f"Frame 0, Objeto y PSF - Stack: {val_sample_info['module_path'].name}", fontsize=14)
    plt.tight_layout()
    
    obj_plot_path = save_dir / "inspection_frame0_and_psf.png"
    plt.savefig(obj_plot_path, dpi=300)
    plt.close()
    print(f"--> Gráfica comparativa con PSF guardada exitosamente en: {obj_plot_path}")

    # --- TAREA 2: Espectro de los Modos KL ---
    print("[INFO] Generando gráfica de decaimiento KL...")
    coeff_np = coeff.squeeze().cpu().numpy()
    mean_abs_coeff = np.mean(np.abs(coeff_np), axis=0)
    std_coeff = np.std(coeff_np, axis=0)

    mode_indices = np.arange(1, 120)

    plt.figure(figsize=(10, 5))
    plt.plot(mode_indices, mean_abs_coeff, marker='o', markersize=3, color='crimson', label=r'Amplitud Media $|\alpha_k|$')
    plt.fill_between(mode_indices, mean_abs_coeff - std_coeff, mean_abs_coeff + std_coeff, color='crimson', alpha=0.2, label=r'Desviación ($\sigma$)')
    
    plt.yscale('log')
    plt.xlabel("Índice del Modo KL")
    plt.ylabel("Amplitud del Coeficiente (rad)")
    plt.title("Espectro de Amplitud de los Modos KL")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    
    kl_plot_path = save_dir / "inspection_kl_modes_decay.png"
    plt.savefig(kl_plot_path, dpi=300)
    plt.close()
    print(f"--> Gráfica de modos KL guardada exitosamente en: {kl_plot_path}")

if __name__ == "__main__":
    import traceback
    try:
        model_ckpt = "/scratch/paulabp/TFM/run_outputs_v6_50_acc_sched_instance_norm_1channel_multipFFT_phaseonly_fixed_v4_prueba_pupila/best_model.pt"
        data_dir = "/scratch/paulabp/TFM/images/images_for_network/FFT/mult_FFTs"
        orig_data_dir = "/scratch/paulabp/TFM/images/images_for_network/originals_cropped"
        output_dir = "/scratch/paulabp/TFM/run_outputs_v6_50_acc_sched_instance_norm_1channel_multipFFT_phaseonly_fixed_v4_PSF_v6_prueba_pupila_entrenamiento_corregido/run_outputs_comprobacion_50/plots"
        
        evaluate_reconstruction_and_modes(model_ckpt, data_dir, orig_data_dir, save_dir=output_dir)
    except Exception as e:
        print("\n=================== ERROR CAPTURADO ===================")
        traceback.print_exc()
        print("=======================================================\n")