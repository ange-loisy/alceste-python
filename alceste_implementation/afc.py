import numpy as np

def calc_afc(data):
    row_sums = data.sum(axis=1)
    col_sums = data.sum(axis=0)
    n = data.sum()
    
    P = data / n
    r = row_sums / n
    c = col_sums / n
    
    E = np.outer(r, c)
    S = (P - E) / np.sqrt(E)
    
    U, D, Vt = np.linalg.svd(S, full_matrices=False)
    F = U * D
    G = Vt.T * D
    return F, G, col_sums
