import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

IMG_SIZE = 256


def normalize_lighting(img):
    """ปรับแสงให้สม่ำเสมอด้วย CLAHE บนช่อง L ของ LAB"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def segment_leaf(img):
    """สร้าง mask เฉพาะส่วนที่เป็นใบ (เขียว-เหลือง-น้ำตาล) แล้วเก็บแค่ก้อนที่ใหญ่ที่สุด"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (10, 40, 30), (90, 255, 255))

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    largest = max(contours, key=cv2.contourArea)
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [largest], -1, 255, thickness=-1)  # เติมเต็มรวมจุดแผลด้านใน
    return clean


def validate_image(img):
    if img is None or img.size == 0:
        return False, "ไม่สามารถอ่านไฟล์ภาพได้"
    h, w = img.shape[:2]
    if h < 50 or w < 50:
        return False, "ภาพมีขนาดเล็กเกินไป (ต้องไม่ต่ำกว่า 50x50 พิกเซล)"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if gray.mean() < 15:
        return False, "ภาพมืดเกินไป กรุณาถ่ายใหม่ในที่ที่มีแสงเพียงพอ"

    small = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    mask = segment_leaf(normalize_lighting(small))
    if (mask > 0).mean() < 0.05:
        return False, "ไม่พบใบข้าวในภาพ กรุณาถ่ายให้ใบอยู่กลางภาพและชัดเจน"
    return True, "OK"


def extract_features(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = normalize_lighting(img)
    mask = segment_leaf(img)
    leaf = mask > 0
    if leaf.sum() < 100:          # กันกรณีหาใบไม่เจอ
        leaf = np.ones(mask.shape, dtype=bool)

    features = []

    # 1) สี HSV เฉพาะพิกเซลใบ
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    for i in range(3):
        ch = hsv[:, :, i][leaf]
        features += [ch.mean(), ch.std()]

    # 2) สี RGB เฉพาะพิกเซลใบ
    for i in range(3):
        ch = img[:, :, i][leaf]
        features += [ch.mean(), ch.std()]

    # 3) GLCM: ครอปเฉพาะกรอบใบ แล้วเติมพื้นหลังด้วยค่าเฉลี่ยของใบ
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(leaf)
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
    crop_mask = leaf[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    crop[~crop_mask] = int(gray[leaf].mean())

    glcm = graycomatrix(crop, distances=[1],
                        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=256, symmetric=True, normed=True)
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        features += list(graycoprops(glcm, prop).flatten())

    # 4) LBP เฉพาะพิกเซลใบ
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp[leaf], bins=10, range=(0, 10))
    hist = hist.astype("float") / (hist.sum() + 1e-7)
    features += list(hist)

    return np.array(features, dtype=np.float32)