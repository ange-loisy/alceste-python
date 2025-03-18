import numpy as np
import matplotlib.pyplot as plt
import utils

data = utils.create_matrix(utils.clean_corpus("../corpus_litterature"))

# Convertir les étiquettes en liste pour éviter les problèmes d'indexation
col_labels = list(data.columns)

col_sums = data.sum(axis=0)
G = utils.calc_afc(data)[1]

Gx = G[:, 0]
Gy = G[:, 1]
min_x, max_x = Gx.min(), Gx.max()
min_y, max_y = Gy.min(), Gy.max()

canvas_width, canvas_height = 800, 600

def scale(val, min_val, max_val, new_min, new_max):
    return new_min + (val - min_val) / (max_val - min_val) * (new_max - new_min)

scaled_positions = []
for i in range(G.shape[0]):
    x = scale(G[i, 0], min_x, max_x, 50, canvas_width - 50)
    y = scale(G[i, 1], min_y, max_y, 50, canvas_height - 50)
    scaled_positions.append([x, y])
scaled_positions = np.array(scaled_positions)

font_sizes = 10 + (col_sums // 50)

def get_bbox(pos, font_size, word):
    x, y = pos
    width = font_size * 0.6 * len(word)
    height = font_size
    return (x - width / 2, y - height / 2, x + width / 2, y + height / 2)

def overlap(bbox1, bbox2):
    x1, y1, x2, y2 = bbox1
    a1, b1, a2, b2 = bbox2
    return not (x2 < a1 or a2 < x1 or y2 < b1 or b2 < y1)

positions = scaled_positions.copy()
num_iter = 1000
for _ in range(num_iter):
    moved = False
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            bbox1 = get_bbox(positions[i], font_sizes[i], col_labels[i])
            bbox2 = get_bbox(positions[j], font_sizes[j], col_labels[j])
            if overlap(bbox1, bbox2):
                diff = positions[i] - positions[j]
                if np.allclose(diff, 0):
                    diff = np.random.rand(2) - 0.5
                norm = np.linalg.norm(diff)
                if norm == 0:
                    continue
                move = diff / norm * 2  # décalage de 2 pixels
                positions[i] += move
                positions[j] -= move
                moved = True
    if not moved:
        break

plt.figure(figsize=(8, 6))
plt.xlim(0, canvas_width)
plt.ylim(0, canvas_height)
plt.gca().invert_yaxis()

for i in range(len(positions)):
    plt.text(positions[i][0], positions[i][1], col_labels[i],
             fontsize=int(font_sizes[i]), color='red', ha='center', va='center')
plt.title("Nuage de mots AFC ajusté (similaire à Iramuteq)")
plt.show()

