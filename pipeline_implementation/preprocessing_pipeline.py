import argparse
import os
from PIL import Image, ImageOps


def process_image(img_path, target_size=224):
    try:
        # Open image directly
        img = Image.open(img_path)

        # Auto-orient using EXIF
        img = ImageOps.exif_transpose(img)

        # Convert to RGB
        img = img.convert("RGB")

        # Resize while preserving aspect ratio
        img.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)

        # Pad to exact square size
        delta_w = target_size - img.size[0]
        delta_h = target_size - img.size[1]
        padding = (
            delta_w // 2, delta_h // 2,
            delta_w - (delta_w // 2),
            delta_h - (delta_h // 2)
        )
        img = ImageOps.expand(img, padding, fill=(0, 0, 0))

        return img
    except Exception as e:
        print(f"Skipping {img_path}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Standard Image Preprocessing Pipeline")
    parser.add_argument("-i", "--input", required=True, help="Input directory path")
    parser.add_argument("-o", "--output", required=True, help="Output directory path")
    parser.add_argument("-n", "--name", required=True, help="Base name for output files")
    parser.add_argument("-t", "--target", type=int, default=224, help="Target size (default 224)")

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    if not os.path.exists(args.output):
        os.makedirs(args.output)

    # Collect valid image files
    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    files = [f for f in os.listdir(args.input) if f.lower().endswith(valid_exts)]
    files.sort()

    if not files:
        print("No images found in input directory.")
        return

    count = 0
    print(f"Starting processing of {len(files)} images...")

    for i, filename in enumerate(files):
        img_path = os.path.join(args.input, filename)

        processed_img = process_image(img_path, args.target)

        if processed_img:
            # Construct new filenames
            new_filename = f"{args.name}_{i + 1}.jpg"
            save_path = os.path.join(args.output, new_filename)

            # Save as JPEG with high quality
            processed_img.save(save_path, quality=100)
            count += 1

            if count % 100 == 0:
                print(f"Processed {count} images...")

    print(f"Success! Processed {count}/{len(files)} images.")
    print(f"Saved to: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()