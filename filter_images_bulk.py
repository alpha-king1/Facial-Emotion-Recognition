import os
import cv2
import numpy as np

def display_images(images, size=(100, 100)):
    rows = []
    for i in range(0, len(images), 3):
        row_imgs = images[i:i+3]
        row_resized = [cv2.resize(img, size) for img in row_imgs]
        rows.append(np.hstack(row_resized))
    return np.vstack(rows)

def filter_images_batch(folder_path, batch_size=3):
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort()

    print(f"Found {len(image_files)} images in {folder_path}")

    i = 0
    while i < len(image_files):
        batch_files = image_files[i:i + batch_size]
        images = []

        for fname in batch_files:
            img_path = os.path.join(folder_path, fname)
            img = cv2.imread(img_path)
            if img is not None:
                images.append(img)
            else:
                print(f"⚠️ Couldn't read: {fname}")

        if not images:
            i += batch_size
            continue

        grid = display_images(images)
        cv2.imshow(f"[{i+1}/{len(image_files)}] Press 'd' to delete, 'k' to keep", grid)
        key = cv2.waitKey(0)

        if key == ord('d'):
            for fname in batch_files:
                os.remove(os.path.join(folder_path, fname))
            print(f"❌ Deleted: {batch_files}")
        elif key == ord('k'):
            print(f"✅ Kept: {batch_files}")
        else:
            print("⏭️ Skipped batch.")

        i += batch_size
        cv2.destroyAllWindows()

    print("🧹 Finished filtering.")

if __name__ == "__main__":
    folder = input("Enter full path to emotion folder: ").strip()
    if os.path.exists(folder):
        filter_images_batch(folder)
    else:
        print("❌ Folder not found. Please check the path.")
