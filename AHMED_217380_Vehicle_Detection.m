
% Get the full path to the MATLAB script
matlab_script_path = fullfile(pwd, 'AHMED_217380_Vehicle_Detection.m');

% Get the path to the directory containing the script
script_directory = fileparts(matlab_script_path);

% Specify the names of the configuration and weights files
config_file_name = 'yolov3.cfg';
weights_file_name = 'yolov3.weights';

% Create the full file paths for the configuration and weights files
config_file_path = fullfile(script_directory, config_file_name);
weights_file_path = fullfile(script_directory, weights_file_name);

% Load the YOLOv3 object detection network
net = deepLearningDetector(config_file_path, weights_file_path);

% Read video file (change this to the video you want to process)
video_file_path = 'Case1.wmv';
video = VideoReader(video_file_path);

% Define ROI (region of interest)
roi = [500 50 800 450];

% Loop through video frames
while hasFrame(video)
    % Read frame
    frame = readFrame(video);
    
    % Crop ROI
    frame_roi = imcrop(frame, roi);
    
    % Perform object detection using YOLOv3
    [bboxes, scores, labels] = detect(net, frame_roi);
    
    % Select only vehicle objects
    vehicle_idx = strcmp(labels, 'car') | strcmp(labels, 'bus') | strcmp(labels, 'truck');
    vehicle_bboxes = bboxes(vehicle_idx, :);
    
    % Segment vehicle objects
    for i = 1:size(vehicle_bboxes, 1)
        bbox = vehicle_bboxes(i, :);
        vehicle_roi = imcrop(frame_roi, bbox);
        vehicle_gray = rgb2gray(vehicle_roi);
        vehicle_bw = imbinarize(vehicle_gray);
        vehicle_segmented = vehicle_roi .* uint8(vehicle_bw);
        % Write the segmented vehicle back at the same position, kept inside the frame
        bbox = round(bbox);
        r1 = max(bbox(2), 1);
        c1 = max(bbox(1), 1);
        r2 = min(r1 + size(vehicle_segmented, 1) - 1, size(frame_roi, 1));
        c2 = min(c1 + size(vehicle_segmented, 2) - 1, size(frame_roi, 2));
        frame_roi(r1:r2, c1:c2, :) = vehicle_segmented(1:(r2-r1+1), 1:(c2-c1+1), :);
    end
    
    % Show video frame with vehicle segmentation
    imshow(frame_roi);
    drawnow;
end
