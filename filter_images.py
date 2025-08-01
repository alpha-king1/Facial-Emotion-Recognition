import os
import cv2

def filter_images(folder_path):
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort()  # So images appear in same order every time

    print(f"Found {len(image_files)} images in {folder_path}")

    for i, image_file in enumerate(image_files):
        image_path = os.path.join(folder_path, image_file)
        img = cv2.imread(image_path)

        if img is None:
            print(f"Could not read image: {image_file}")
            continue

        cv2.imshow("Press 'd' to delete, any other key to keep", img)
        key = cv2.waitKey(0)

        if key == ord('d'):
            os.remove(image_path)
            print(f"[{i+1}/{len(image_files)}] Deleted: {image_file}")
        else:
            print(f"[{i+1}/{len(image_files)}] Kept: {image_file}")

        cv2.destroyAllWindows()

    print("✅ Finished filtering.")

if __name__ == "__main__":
    # 👉 Replace with the path to your emotion folder (e.g., "fer2013/train/happy")
    folder = input("Enter full path to emotion folder: ").strip()
    if os.path.exists(folder):
        filter_images(folder)
    else:
        print("❌ Folder not found. Please check the path.")
