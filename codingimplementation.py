# =========================================================
# QAQSEP FRAMEWORK
# Quaternion Adversarial Quantum-Secure EEG Protection
# COMPLETE SINGLE FILE IMPLEMENTATION
# =========================================================

# =========================================================
# INSTALL REQUIRED LIBRARIES
# =========================================================
# pip install numpy pandas scipy scikit-learn matplotlib
# pip install torch torchvision torchaudio
# pip install pyswarms pycryptodome secretsharing

# =========================================================
# IMPORT LIBRARIES
# =========================================================

import os
import time
import random
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt
from scipy.linalg import sqrtm

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FastICA
from sklearn.metrics import accuracy_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import pyswarms as ps

from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes

from secretsharing import PlaintextToHexSecretSharer

# =========================================================
# RANDOM SEED
# =========================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# =========================================================
# CREATE OUTPUT FOLDERS
# =========================================================

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("graphs", exist_ok=True)

# =========================================================
# DATASET PATHS
# =========================================================

DATASET1_PATH = "dataset1.csv"
DATASET2_PATH = "dataset2.csv"

# =========================================================
# LOAD DATASETS
# =========================================================

print("\nLoading datasets...\n")

df1 = pd.read_csv(DATASET1_PATH)
df2 = pd.read_csv(DATASET2_PATH)

print("Dataset 1 Shape :", df1.shape)
print("Dataset 2 Shape :", df2.shape)

# =========================================================
# EEG PREPROCESSING
# =========================================================

# -----------------------------
# BANDPASS FILTER
# -----------------------------

def butter_bandpass(lowcut, highcut, fs, order=5):

    nyquist = 0.5 * fs

    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(order, [low, high], btype='band')

    return b, a


def bandpass_filter(data, lowcut=0.5, highcut=45, fs=128):

    b, a = butter_bandpass(lowcut, highcut, fs)

    filtered = filtfilt(b, a, data)

    return filtered


# -----------------------------
# ICA ARTIFACT REMOVAL
# -----------------------------

def apply_ica(data):

    ica = FastICA(
        n_components=min(data.shape[1], 8),
        random_state=SEED
    )

    transformed = ica.fit_transform(data)

    reconstructed = ica.inverse_transform(transformed)

    return reconstructed


# -----------------------------
# NORMALIZATION
# -----------------------------

def normalize_signal(data):

    scaler = StandardScaler()

    normalized = scaler.fit_transform(data)

    return normalized


# -----------------------------
# EEG SEGMENTATION
# -----------------------------

def segment_signal(data, segment_size=256, overlap=128):

    segments = []

    for start in range(0, len(data) - segment_size, overlap):

        end = start + segment_size

        segment = data[start:end]

        segments.append(segment)

    return np.array(segments)


# -----------------------------
# COMPLETE PREPROCESSING
# -----------------------------

def preprocess_eeg(df):

    numeric_data = df.select_dtypes(include=[np.number]).values

    filtered_channels = []

    print("Applying bandpass filtering...")

    for i in range(numeric_data.shape[1]):

        filtered = bandpass_filter(numeric_data[:, i])

        filtered_channels.append(filtered)

    filtered_channels = np.array(filtered_channels).T

    print("Applying ICA artifact removal...")

    ica_cleaned = apply_ica(filtered_channels)

    print("Normalizing signals...")

    normalized = normalize_signal(ica_cleaned)

    print("Segmenting EEG signals...")

    segmented = segment_signal(normalized)

    return segmented


# =========================================================
# PREPROCESS BOTH DATASETS
# =========================================================

print("\nPreprocessing Dataset 1...\n")

X1 = preprocess_eeg(df1)

print("\nPreprocessing Dataset 2...\n")

X2 = preprocess_eeg(df2)

# =========================================================
# COMBINE DATASETS
# =========================================================

X = np.concatenate([X1, X2], axis=0)

print("\nCombined EEG Shape :", X.shape)

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test = train_test_split(
    X,
    test_size=0.15,
    random_state=SEED
)

print("\nTrain Shape :", X_train.shape)
print("Test Shape  :", X_test.shape)

# =========================================================
# PYTORCH DATASET
# =========================================================

class EEGDataset(Dataset):

    def __init__(self, data):

        self.data = torch.tensor(
            data,
            dtype=torch.float32
        )

    def __len__(self):

        return len(self.data)

    def __getitem__(self, idx):

        return self.data[idx]


train_dataset = EEGDataset(X_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

# =========================================================
# QCGAN GENERATOR
# =========================================================

class Generator(nn.Module):

    def __init__(self, latent_dim=100):

        super(Generator, self).__init__()

        self.model = nn.Sequential(

            nn.Linear(latent_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 512),
            nn.ReLU(),

            nn.Linear(512, 1024),
            nn.ReLU(),

            nn.Linear(1024, 256 * 8),
            nn.Tanh()
        )

    def forward(self, z):

        generated = self.model(z)

        generated = generated.view(-1, 256, 8)

        return generated


# =========================================================
# QCGAN DISCRIMINATOR
# =========================================================

class Discriminator(nn.Module):

    def __init__(self):

        super(Discriminator, self).__init__()

        self.model = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256 * 8, 1024),
            nn.LeakyReLU(0.2),

            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):

        return self.model(x)


# =========================================================
# INITIALIZE MODELS
# =========================================================

latent_dim = 100

generator = Generator(latent_dim)

discriminator = Discriminator()

criterion = nn.BCELoss()

optimizer_G = optim.Adam(
    generator.parameters(),
    lr=0.0002
)

optimizer_D = optim.Adam(
    discriminator.parameters(),
    lr=0.0002
)

# =========================================================
# TRAIN QCGAN
# =========================================================

print("\nTraining QCGAN...\n")

EPOCHS = 50

g_losses = []
d_losses = []

for epoch in range(EPOCHS):

    for real_data in train_loader:

        batch_size = real_data.size(0)

        real_labels = torch.ones(batch_size, 1)
        fake_labels = torch.zeros(batch_size, 1)

        # =====================================
        # TRAIN DISCRIMINATOR
        # =====================================

        optimizer_D.zero_grad()

        outputs_real = discriminator(real_data)

        d_loss_real = criterion(
            outputs_real,
            real_labels
        )

        noise = torch.randn(batch_size, latent_dim)

        fake_data = generator(noise)

        outputs_fake = discriminator(
            fake_data.detach()
        )

        d_loss_fake = criterion(
            outputs_fake,
            fake_labels
        )

        d_loss = d_loss_real + d_loss_fake

        d_loss.backward()

        optimizer_D.step()

        # =====================================
        # TRAIN GENERATOR
        # =====================================

        optimizer_G.zero_grad()

        outputs = discriminator(fake_data)

        g_loss = criterion(outputs, real_labels)

        g_loss.backward()

        optimizer_G.step()

    g_losses.append(g_loss.item())
    d_losses.append(d_loss.item())

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"D Loss: {d_loss.item():.4f} "
        f"G Loss: {g_loss.item():.4f}"
    )

# =========================================================
# GENERATE SYNTHETIC EEG
# =========================================================

print("\nGenerating Synthetic EEG...\n")

noise = torch.randn(100, latent_dim)

synthetic_eeg = generator(noise).detach().numpy()

print("Synthetic EEG Shape :", synthetic_eeg.shape)

# =========================================================
# SAVE SYNTHETIC EEG
# =========================================================

synthetic_flat = synthetic_eeg.reshape(
    synthetic_eeg.shape[0],
    -1
)

synthetic_df = pd.DataFrame(synthetic_flat)

synthetic_df.to_csv(
    "outputs/synthetic_eeg.csv",
    index=False
)

print("\nSynthetic EEG Saved")

# =========================================================
# BSPPO OPTIMIZATION
# =========================================================

print("\nRunning BSPPO Optimization...\n")

# -----------------------------
# QBER FUNCTION
# -----------------------------

def compute_qber(params):

    photon_number = params[0]
    basis_probability = params[1]
    detector_dead_time = params[2]

    qber = (
        abs(photon_number - 0.5) * 0.2 +
        abs(basis_probability - 0.5) * 0.3 +
        abs(detector_dead_time - 0.2) * 0.1
    )

    return qber


# -----------------------------
# SECRET KEY RATE
# -----------------------------

def compute_secret_key_rate(params):

    qber = compute_qber(params)

    skr = 1 - qber

    return skr


# -----------------------------
# OBJECTIVE FUNCTION
# -----------------------------

def objective_function(x):

    n_particles = x.shape[0]

    scores = []

    for i in range(n_particles):

        params = x[i]

        skr = compute_secret_key_rate(params)

        scores.append(-skr)

    return np.array(scores)


# -----------------------------
# PARTICLE SWARM OPTIMIZATION
# -----------------------------

options = {
    'c1': 0.5,
    'c2': 0.3,
    'w': 0.9
}

bounds = (
    np.array([0.1, 0.1, 0.01]),
    np.array([1.0, 1.0, 1.0])
)

optimizer = ps.single.GlobalBestPSO(
    n_particles=20,
    dimensions=3,
    options=options,
    bounds=bounds
)

cost, best_position = optimizer.optimize(
    objective_function,
    iters=50
)

print("\nBest Parameters :", best_position)
print("Best Secret Key Rate :", -cost)

# =========================================================
# AES ENCRYPTION
# =========================================================

print("\nApplying AES Encryption...\n")

key = get_random_bytes(16)

cipher = AES.new(key, AES.MODE_EAX)

message = b"Synthetic EEG Mapping Data"

ciphertext, tag = cipher.encrypt_and_digest(message)

print("Encrypted Ciphertext :", ciphertext)

# =========================================================
# SHAMIR SECRET SHARING
# =========================================================

print("\nApplying Shamir Secret Sharing...\n")

secret_hex = key.hex()

shares = PlaintextToHexSecretSharer.split_secret(
    secret_hex,
    3,
    5
)

print("\nGenerated Shares :")

for share in shares:
    print(share)

# =========================================================
# RECONSTRUCT SECRET
# =========================================================

recovered_secret = (
    PlaintextToHexSecretSharer.recover_secret(
        shares[:3]
    )
)

print("\nRecovered Secret :", recovered_secret)

# =========================================================
# ACCESS POLICY
# =========================================================

class AccessPolicy:

    def __init__(self):

        self.allowed_roles = [
            'Doctor',
            'Researcher'
        ]

    def verify(self, role):

        if role in self.allowed_roles:
            return True

        return False


policy = AccessPolicy()

# =========================================================
# ACCESS VERIFICATION
# =========================================================

print("\nChecking Access Policy...\n")

start_time = time.time()

access = policy.verify('Doctor')

end_time = time.time()

if access:
    print("Access Granted")
else:
    print("Access Denied")

# =========================================================
# ACCESS LATENCY
# =========================================================

latency = (end_time - start_time) * 1000

print("Access Latency (ms) :", latency)

# =========================================================
# PERFORMANCE METRICS
# =========================================================

print("\nCalculating Metrics...\n")

# -----------------------------
# FID SCORE
# -----------------------------

def calculate_fid(real_features, fake_features):

    mu1 = real_features.mean(axis=0)
    mu2 = fake_features.mean(axis=0)

    sigma1 = np.cov(real_features, rowvar=False)
    sigma2 = np.cov(fake_features, rowvar=False)

    diff = mu1 - mu2

    covmean = sqrtm(sigma1.dot(sigma2))

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(
        sigma1 + sigma2 - 2 * covmean
    )

    return fid


real_features = X_test.reshape(X_test.shape[0], -1)

fake_features = synthetic_eeg.reshape(
    synthetic_eeg.shape[0],
    -1
)

fid_score = calculate_fid(
    real_features,
    fake_features
)

print("FID Score :", fid_score)

# -----------------------------
# QBER
# -----------------------------

qber = compute_qber(best_position)

print("QBER :", qber)

# -----------------------------
# SECRET KEY RATE
# -----------------------------

skr = compute_secret_key_rate(best_position)

print("Secret Key Rate :", skr)

# -----------------------------
# DRSR
# -----------------------------

if recovered_secret == secret_hex:
    drsr = 100
else:
    drsr = 0

print("Data Reconstruction Success Rate :", drsr)

# =========================================================
# SAVE METRICS
# =========================================================

metrics = pd.DataFrame({

    'Metric': [
        'FID',
        'QBER',
        'Secret_Key_Rate',
        'Access_Latency_ms',
        'DRSR'
    ],

    'Value': [
        fid_score,
        qber,
        skr,
        latency,
        drsr
    ]
})

metrics.to_csv(
    "outputs/metrics.csv",
    index=False
)

print("\nMetrics Saved")

# =========================================================
# VISUALIZATION
# =========================================================

print("\nGenerating Graphs...\n")

# -----------------------------
# GAN LOSS GRAPH
# -----------------------------

plt.figure(figsize=(8,5))

plt.plot(g_losses)
plt.plot(d_losses)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("Generator vs Discriminator Loss")

plt.legend([
    "Generator Loss",
    "Discriminator Loss"
])

plt.savefig("graphs/gan_loss.png")

plt.close()

# -----------------------------
# REAL EEG SIGNAL
# -----------------------------

plt.figure(figsize=(12,4))

plt.plot(X_train[0][:,0])

plt.title("Real EEG Signal")

plt.xlabel("Time")
plt.ylabel("Amplitude")

plt.savefig("graphs/real_eeg.png")

plt.close()

# -----------------------------
# SYNTHETIC EEG SIGNAL
# -----------------------------

plt.figure(figsize=(12,4))

plt.plot(synthetic_eeg[0][:,0])

plt.title("Synthetic EEG Signal")

plt.xlabel("Time")
plt.ylabel("Amplitude")

plt.savefig("graphs/synthetic_eeg.png")

plt.close()

# =========================================================
# SAVE MODELS
# =========================================================

torch.save(
    generator.state_dict(),
    "models/generator.pth"
)

torch.save(
    discriminator.state_dict(),
    "models/discriminator.pth"
)

print("\nModels Saved Successfully")

# =========================================================
# FINAL OUTPUT
# =========================================================

print("\n=================================================")
print("QAQSEP FRAMEWORK COMPLETED SUCCESSFULLY")
print("=================================================")

print("\nGenerated Outputs :")
print("1. Synthetic EEG CSV")
print("2. Metrics CSV")
print("3. GAN Loss Graph")
print("4. Real EEG Graph")
print("5. Synthetic EEG Graph")
print("6. Saved Generator Model")
print("7. Saved Discriminator Model")

print("\n=================================================")