import copy
import pickle
import os
import cv2
import pandas as pd
import numpy as np


class TaggingSystem:
    def __init__(self, csv_file, background_image, routine_map_file_name):
        self.current_index_list = None
        self.csv_file = csv_file

        # Load the routine heat map
        if not os.path.exists(routine_map_file_name):
            raise FileNotFoundError(f"Routine map file not found at: {routine_map_file_name}")
        with open(routine_map_file_name, 'rb') as f:
            self.routine_map = pickle.load(f)

        # Overlay heatmap over background
        heat_map = self.create_heat_map()
        background = cv2.imread(background_image)
        if background is None:
            raise FileNotFoundError(f"Background image not found at: {background_image}")
        self.background_image = cv2.addWeighted(background, 0.3, heat_map, 0.7, 0)

        # Load the tracked objects CSV
        self.data = pd.read_csv(self.csv_file)
        # Initialize 'tag' column if it doesn't exist
        if 'tag' not in self.data.columns:
            self.data['tag'] = ''

        self.current_track_list = self.data['track_id'].unique()
        self.current_track_indx = 0
        self.current_track = self.current_track_list[self.current_track_indx]

        self.key_pressed = 0
        self.current_track_df = None
        self.extract_track_data()

        self.current_index = 0
        self.continous_play = False
        self.title = None
        self.run_main_loop()

    def create_heat_map(self):
        # Normalize the routine map to be between 0 and 255
        normalized_map = cv2.normalize(self.routine_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        # Apply the JET colormap
        return cv2.applyColorMap(normalized_map, cv2.COLORMAP_JET)

    def run_main_loop(self):
        while self.key_pressed != 27:  # 27 is the ASCII code for the ESC key
            self.display_image()

            # Update the window title according to tag
            current_tag = self.data.loc[self.current_index_list[self.current_index], 'tag']
            if pd.isna(current_tag) or current_tag == '':
                self.title = 'Tag this track: (y) Anomaly / (n) Routine'
            elif current_tag == 1.0:
                self.title = 'Tagged as: Anomaly'
            else:
                self.title = 'Tagged as: Routine'

            # Toggle play mode with 'p'
            if self.key_pressed == ord('p'):
                self.continous_play = not self.continous_play

            # Next image with 'f' (forward)
            if self.key_pressed == ord('f'):
                self.current_index = (self.current_index + 1) % len(self.current_index_list)

            # Previous image with 'b' (backward)
            if self.key_pressed == ord('b'):
                self.current_index = (self.current_index - 1 + len(self.current_index_list)) % len(
                    self.current_index_list)

            # Mark as Anomaly with 'y'
            if self.key_pressed == ord('y'):
                print(f'✔ Track ID {self.current_track} tagged as -> Anomaly')
                self.data.loc[self.data['track_id'] == self.current_track, 'tag'] = 1.0
                self.data.to_csv('tagged.csv', index=False)  # Save to the output file
                self.key_pressed = 32  # Automatically move to next track

            # Mark as Routine with 'n'
            if self.key_pressed == ord('n'):
                print(f'✔ Track ID {self.current_track} tagged as -> Routine')
                self.data.loc[self.data['track_id'] == self.current_track, 'tag'] = 0.0
                self.data.to_csv('tagged.csv', index=False)  # Save to the output file
                self.key_pressed = 32  # Automatically move to next track

            # Move to next track with 'space'
            if self.key_pressed == 32:
                if self.current_track_indx < len(self.current_track_list) - 1:
                    self.current_track_indx += 1
                    self.current_track = self.current_track_list[self.current_track_indx]
                    self.extract_track_data()
                else:
                    print("🎉 All tracks have been processed. Exiting... 🏁")
                    break

            # Move to previous track with 'backspace'
            if self.key_pressed == 8:
                self.current_track_indx = max(0, self.current_track_indx - 1)
                self.current_track = self.current_track_list[self.current_track_indx]
                self.extract_track_data()

            if self.continous_play:
                self.current_index = (self.current_index + 1) % len(self.current_index_list)
                cv2.waitKey(33)  # Add a small delay for continuous play

        # Final save to the specified output file upon exiting
        self.data.to_csv('tagged.csv', index=False)
        print("Final tags saved to tagged.csv")

    def extract_track_data(self):
        if self.data.empty:
            raise SystemExit("CSV file is empty. Exiting.")

        # Find all rows for the current track_id
        self.current_track_df = self.data[self.data['track_id'] == self.current_track].copy()

        # If a track ID from the list somehow has no data, skip to the next valid one
        while self.current_track_df.empty and self.current_track_indx < len(self.current_track_list) - 1:
            print(f"Skipping empty track ID: {self.current_track}")
            self.current_track_indx += 1
            self.current_track = self.current_track_list[self.current_track_indx]
            self.current_track_df = self.data[self.data['track_id'] == self.current_track].copy()

        self.current_index_list = self.current_track_df.index.tolist()
        self.current_index = 0  # Reset image index to the start of the new track

    def display_image(self):
        # Get the master index for the current frame from the DataFrame
        current_master_index = self.current_index_list[self.current_index]

        # --- THIS IS THE CORRECTED AND COMPLETED LOGIC ---

        # 1. Parse the bounding box string robustly
        bbox_str = self.current_track_df.loc[current_master_index, 'bbox'].strip('[]').replace(' ', '')
        bbox = [int(val) for val in bbox_str.split(',') if val]
        x1, y1, x2, y2 = bbox

        # 2. Prepare the display image and get metadata
        self.display_img = copy.deepcopy(self.background_image)
        track_id = self.current_track_df.loc[current_master_index, 'track_id']
        object_name = self.current_track_df.loc[current_master_index, 'object_name']
        confidence = np.round(self.current_track_df.loc[current_master_index, 'confidence'], 2)

        # 3. Get the 'counts' from the routine map using correct (y, x) indexing
        map_h, map_w = self.routine_map.shape
        # Use safe coordinates to prevent out-of-bounds errors
        safe_y1, safe_x1 = max(0, y1), max(0, x1)
        safe_y2, safe_x2 = min(map_h, y2), min(map_w, x2)

        counts = 0
        if safe_y2 > safe_y1 and safe_x2 > safe_x1:
            counts = np.round(np.mean(self.routine_map[safe_y1:safe_y2, safe_x1:safe_x2]), 0)

        # 4. Draw the bounding box rectangle on the display image
        cv2.rectangle(self.display_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 5. Draw the text information above the bounding box
        text = f"ID: {track_id}, Obj: {object_name} {confidence}, counts: {counts}"
        cv2.putText(self.display_img, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 6. Read the cropped bounding box image
        bbox_image_path = self.current_track_df.loc[current_master_index, 'bbox_image_path']
        if os.path.exists(bbox_image_path):
            self.bbox_image = cv2.imread(bbox_image_path)
        else:
            self.bbox_image = np.zeros((72, 72, 3), dtype=np.uint8)  # Placeholder if not found

        # 7. Resize the cropped image and place it inside the bounding box
        bbox_width = x2 - x1
        bbox_height = y2 - y1
        if bbox_width > 0 and bbox_height > 0:
            resized_bbox_image = cv2.resize(self.bbox_image, (bbox_width, bbox_height))
            self.display_img[y1:y2, x1:x2] = resized_bbox_image

        cv2.imshow('image', self.display_img)
        cv2.setWindowTitle('image', self.title)
        self.key_pressed = cv2.waitKey(0)  # Wait indefinitely for a key press


def main():
    # Note: This tool saves output to 'tagged.csv' by default inside the class.
    app = TaggingSystem(csv_file="tracked_objects.csv",
                        background_image='background.png',
                        routine_map_file_name='routine_map.pkl')
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
