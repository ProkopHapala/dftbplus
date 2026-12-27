"""The 14 numbers (start of the network, see LABBOOK) as debug/omm_local/npy/theta_1e-04.npy, for a new computer. Run in scripts/LBO_ML: python3 theta14.py"""
import numpy as np, os
d = '../../debug/omm_local'; os.makedirs(f'{d}/npy', exist_ok=True); os.makedirs(f'{d}/sih', exist_ok=True)
t = {}
t.update({(0, 'H', 's'): 0.12324479257691663, (1, 'H', 's'): 0.05948648844374763})
t.update({(0, 'C', 's'): 0.12338929746611457, (1, 'C', 's'): 0.03572998286547832, (0, 'C', 'p'): 0.1264350555001426, (1, 'C', 'p'): 0.04927988481948942})
t.update({(0, 'N', 's'): 0.10354512357946148, (1, 'N', 's'): 0.1050176713803804, (0, 'N', 'p'): 0.14532651023848867, (1, 'N', 'p'): 0.08642640570986716})
t.update({(0, 'O', 's'): -0.2473836008926329, (1, 'O', 's'): -0.20544978349872337, (0, 'O', 'p'): 0.10221749194703146, (1, 'O', 'p'): 0.03498202663857545})
np.save(f'{d}/npy/theta_1e-04.npy', t, allow_pickle=True)
