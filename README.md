CardioAI-Enhancing-Heart-Disease-Classification-with-Large-Language-Model-Assisted-Deep-Learning

Team

Ranya Akram Basharif

Dalya Zaher Alali

Yusra Khalid Waheed

Aia Al-Hawarnehova



Our project, CardioAI, is a hybrid deep learning model optimized with the LLM (LLaMA-3) that analyzes 12-lead ECG signals and classifies five heart diseases with state-of-the-art accuracy of 95.55% and an F1-score of 0.974. The model integrates CNNs to extract detailed waveform features, BiGRUs to capture temporal heartbeat patterns, and an additive attention mechanism to focus on the most diagnostically relevant segments.

To make the results interpretable and clinically useful, we also used a large language model to generate clear, doctor-style reports. We validated our system not only on benchmark datasets but also on real ECG data, confirming that the model performs reliably in real-world clinical settings.

Clinical_local_ECG_Data_Exploration_And_Preprocessing.py
Preprocesses clinical ECG data from Philips XML format using gentle filtering (0.05-100 Hz) to preserve diagnostic features. Outputs HDF5 files compatible with deep learning models.

PTB-XL preprocessing.py
Processes PTB-XL dataset (21k+ ECGs) with bandpass filtering, resampling to 500 Hz, class balancing via oversampling, and quality checks. Generates train/val/test splits in HDF5 format.

model-breakdown-with-LLM.py
Compares 4 ECG classification architectures (CNN-only, GRU-only, CNN+GRU, CNN+GRU+Attention) on PTB-XL. Includes optional LLM-based hyperparameter optimization using Ollama/Llama 3.

PTB-1DCNN+GRU.py
Trains CNN-GRU-Attention model for multi-label ECG classification. Uses mixed precision training, class-weighted BCE loss, early stopping, and achieves F1-score >0.85 and accuracy -> 95.55 on PTB-XL.

XAI-ecg.py
Generates explainable AI insights using Integrated Gradients and attention weights. Produces lead importance rankings, temporal attribution heatmaps, and automated clinical reports.

XAI_cardiologist.py
Interactive demonstration tool for cardiologists. Step-by-step walkthrough showing original ECG → AI prediction → XAI explanation → clinical interpretation. Saves visualizations to demo_outputs/.

Model_Clinical_local_Validation.py
Validates trained model on real-world clinical ECG data. Compares AI predictions with ground truth diagnosis, visualizes attention weights, and performs ST-segment analysis.

Ecg_Xai_Pipeline.py
All-in-one XAI pipeline combining data loading, model inference, Integrated Gradients computation, attention analysis, and clinical report generation in a single executable script.

