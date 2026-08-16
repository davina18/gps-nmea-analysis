import re
import numpy as np
import matplotlib.pyplot as plt
import math

#--------------------------------------------------------------- Helpers --------------------------------------------------------------------#

def coord_to_decimal(coord_str, hemisphere):
    """
    Convert an NMEA coordinate string (lat: DDMM.MMMM or lon: DDDMM.MMMM) to decimal degrees.
    Convert from: DD = whole degrees MM.MMMM = minutes (fractional part of a degree) (e.g. 4739.1234 is 47° and 39.1234 minutes).
    Convert to: decimal degree (e.g. 47.51°)
    """
    # Sanity checks
    coord_str = coord_str.strip()                         
    if not coord_str:                                     
        return None                                       
    if "." not in coord_str:                              
        return None                                       

    # Split degrees and minutes based on position of decimal point
    dot_idx = coord_str.find(".")                           # decimal point index
    mm_start = dot_idx - 2                                  # minutes start two chars before decimal

    degrees_part = coord_str[:mm_start]                     # substring for degrees (lat: DD or lon: DDD)
    minutes_part = coord_str[mm_start:]                     # substring for minutes (MM.MMMM)

    # Convert degrees and minutes to floats
    try:
        degrees = float(degrees_part)                     
        minutes = float(minutes_part)                     
    except ValueError:
        return None                                       

    # Convert to decimal degrees: DD + MM/60
    decimal_degrees = degrees + (minutes / 60.0)

    # Apply hemisphere sign: N/E is positive, S/W is negative
    if hemisphere in ("S", "W"):                                
        decimal_degrees = -decimal_degrees                  # flip sign for S/W hemispheres
    return decimal_degrees

def hms_to_seconds(t_str):
    """
    Convert hhmmss strings to seconds.
    For computing elapsed time.
    """
    hh = int(t_str[0:2])                                    # hours
    mm = int(t_str[2:4])                                    # minutes
    ss = int(t_str[4:6])                                    # seconds
    return hh*3600 + mm*60 + ss

#--------------------------------------------------------------- Parsing --------------------------------------------------------------------#

def parse_gprmc(line):
    """
    GPRMC structure: [$GPRMC identifier, time, status, latitude, N/S, longitude, E/W, speed, course, date, magnetic variation, mode, checksum]
    Parse a single $GPRMC line and return time, status, lat, lon, speed, course, date.
    """
    parts = line.split(",")                               
    if parts[0] != "$GPRMC":                                # ensure identifier is GPRMC
        return None                                       
    time_str = parts[1]                                     # UTC time (hhmmss.sss)
    status = parts[2]                                       # validity status (A=valid, V=void)
    lat_str = parts[3]                                      # latitude string (DDMM.MMMM)
    lat_hem = parts[4]                                      # latitude hemisphere (N/S)
    lon_str = parts[5]                                      # longitude string (DDDMM.MMMM)
    lon_hem = parts[6]                                      # longitude hemisphere (E/W)
    speed_knots_str = parts[7]                              # speed (knots)
    course_deg_str = parts[8]                               # course (degrees)
    date_str = parts[9]                                     # date (DDMMYY)

    # Convert coordinates to decimal degrees
    lat = coord_to_decimal(lat_str, lat_hem)                # convert latitude to decimal degrees
    lon = coord_to_decimal(lon_str, lon_hem)                # convert longitude to decimal degrees

    # Convert speed and course to floats
    speed_knots = float(speed_knots_str) if speed_knots_str else None
    course_deg = float(course_deg_str) if course_deg_str else None

    return {
        "time": time_str,                                   # UTC time
        "status": status,                                   # validity status
        "lat": lat,                                         # latitude degrees (or None)
        "lon": lon,                                         # longitude degrees (or None)
        "speed": speed_knots,                               # speed (or None)
        "course": course_deg,                               # course (or None)
        "date": date_str                                    # date
    }

def parse_nmea_file(filepath):
    """
    Parse an NMEA file.
    """
    readings = []                                         
    with open(filepath, "r") as f:                        
        for line in f:                                    
            line = line.strip()                           
            if not line or line[0] != "$":                  # skip non-NMEA lines
                continue                                  
            if line.startswith("$GPRMC"):                   # ensure identifier is GPRMC
                rec = parse_gprmc(line)                   
                if rec is None:                           
                    continue                                # skip if parsing failed
                readings.append(rec)                        # save parsed reading
    return readings                                       


#--------------------------------------------------------------- Analysis --------------------------------------------------------------------#

def label_motion_condition(readings, speed_threshold=0.5):
    """
    Label a file as 'stationary' or 'moving' based on avg speed over the ground.
    """
    speeds = []
    for r in readings:
        if r["status"] == "A" and r["speed"] is not None:   # collect all speeds
            speeds.append(r["speed"])                                                           
    avg_speed = float(np.mean(speeds))                      # compute average speed
    max_speed = float(np.max(speeds))                       # compute max speed
    if avg_speed < speed_threshold:                         # classify motion condition
        condition = "stationary"    
    else:
        condition = "moving"
    avg_speed = round(avg_speed, 2)
    max_speed = round(max_speed, 2)
    summary = {"avg_speed": avg_speed, "max_speed": max_speed, "total_speeds": len(speeds)}
    return condition, summary

#------------------------------------------------------------- Visualisation -----------------------------------------------------------------#

def plot_trajectories(readings1, readings2, title="Trajectory Comparison"):
    """
    Plot the two lat/lon trajectories on the same plot for comparison.
    """
    # Extract valid coordinates from file 1
    lats1 = []
    lons1 = []
    for r in readings1:
        if r["status"] == "A" and r["lat"] is not None and r["lon"] is not None:
            lats1.append(r["lat"])
            lons1.append(r["lon"])

    # Extract valid coordinates from file 2
    lats2 = []
    lons2 = []
    for r in readings2:
        if r["status"] == "A" and r["lat"] is not None and r["lon"] is not None:
            lats2.append(r["lat"])
            lons2.append(r["lon"])

    # Plot trajectories
    plt.figure(figsize=(7,7))
    plt.plot(lons1, lats1, marker="o", markersize=2, linewidth=1, color="blue", label="File 1")
    plt.plot(lons2, lats2, marker="o", markersize=2, linewidth=1, color="red", label="File 2")
    plt.xlabel("Longitude (°)")
    plt.ylabel("Latitude (°)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.axis("equal")
    plt.show()

#----------------------------------------------------------- Metrics -----------------------------------------------------------------#

def meters_per_degree(lat_deg):
    """
    Define commonly used conversion factors for latitude and longitude.
    """
    # 1° latitude = ~111,120 meters
    lat_m = 111_120.0
    # 1° longitude = ~111,120 * cos(latitude) meters
    lon_m = 111_120.0 * math.cos(math.radians(lat_deg))
    return lat_m, lon_m

def estimate_precision(readings, speed_thresh_knots=0.5):
    results = []
    # Collect stationary or moving coords depending on motion condition
    coords = []
    for r in readings:
        if r["status"] == "A" and r["lat"] is not None and r["lon"] is not None:
            coords.append((r["lat"], r["lon"]))
    
    # Compute mean latitude and longitude
    lats = np.array([p[0] for p in coords])
    lons = np.array([p[1] for p in coords])
    avg_lat, avg_lon = float(np.mean(lats)), float(np.mean(lons))

    # Compute precision (spread of points around the mean)
    m_lat, m_lon = meters_per_degree(avg_lat)               # get conversion factors (meters per degree) at mean latitude
    lat_dists = (lats - avg_lat) * m_lat                    # latitude distances scaled to meters
    lon_dists = (lons - avg_lon) * m_lon                    # longitude distances scaled to meters
    dists = np.sqrt(lat_dists**2 + lon_dists**2)            # Euclidean distances to the mean
    precision = round(float(np.mean(dists)), 2)             # mean Eucllidean distance

    results.append({
        "precision": precision,
        "no_coords": len(coords)
    })
    return results

#----------------------------------------------------------- Additional Information -----------------------------------------------------------------#

def compute_elapsed_time(readings):
    """
    Compute elapsed time (in minutes) from NMEA readings.
    """
    # Collect all valid time and dates from readings
    times = []
    for r in readings:
        if r["status"] == "A":
            if r["time"]:
                times.append(r["time"])
    dates = []
    for r in readings:
        if r["status"] == "A":
            if r["date"]:
                dates.append(r["date"])

    # Get start time and end times
    start_time = times[0]
    end_time = times[-1]

    # Compute elapsed time (in minutes)
    elapsed_time = (hms_to_seconds(end_time) - hms_to_seconds(start_time)) / 60.0

    return round(elapsed_time, 2) 

def compute_total_distance(readings):
    """
    Compute total distance traveled by summing the distances between consecutive coords.
    """
    # Collect valid lat/lon pairs
    coords = []
    for r in readings:
        if r["status"] == "A":
            if r["lat"] is not None and r["lon"] is not None:
                coords.append((r["lat"], r["lon"]))

    total_dist = 0.0
    for i in range(1, len(coords)):
        # Get consecutive coords
        lat1, lon1 = coords[i-1]
        lat2, lon2 = coords[i]
        # Get converstion factors using average latitude of the coords
        m_lat, m_lon = meters_per_degree((lat1+lat2)/2.0)
        # Latitude and longitude distances between the coords
        d_lat = (lat2 - lat1) * m_lat
        d_lon = (lon2 - lon1) * m_lon
        # Euclidean distance between the coords (in metres)
        dist = math.sqrt(d_lat**2 + d_lon**2)
        total_dist = total_dist + dist

    return round(total_dist, 2)

def compute_average_speed(readings):
    """
    Compute average speed over all valid readings.
    """
    # Collect all valid speeds
    speeds = []
    for r in readings:
        if r["status"] == "A":
            if r["speed"] is not None:
                speeds.append(r["speed"])

    # Compute mean speed (in knots)
    avg_speed = float(np.mean(speeds))                   
    return round(avg_speed, 2)          

#----------------------------------------------------------- Usage -----------------------------------------------------------------#

# Parse NMEA files
file1_readings = parse_nmea_file("nmea-test1-1.txt")            
file2_readings = parse_nmea_file("nmea-test2-1.txt")            

# Classify motion condition for each file
label1, summary1 = label_motion_condition(file1_readings)
label2, summary2 = label_motion_condition(file2_readings)

# Print classifications
print(" ")
print("#----------------- Moving Conditions -----------------#")
print("File 1:", label1, summary1)                        
print("File 2:", label2, summary2)
print(" ")

# Plot trajectories
plot_trajectories(file1_readings, file2_readings)

# Print average precision for each mode
print("#----------------- Average Precision -----------------#")
results_stationary = estimate_precision(file1_readings)
results_moving    = estimate_precision(file2_readings)
for r in results_stationary:
    print("stationary:", r)
for r in results_moving:
    print("moving:", r)
print(" ")

# Compute time info for both files
print("#--------------- Additional Information --------------#")
elapsed_mins1 = compute_elapsed_time(file1_readings)
print("File 1 elapsed time (mins):", elapsed_mins1)
elapsed_mins2 = compute_elapsed_time(file2_readings)
print("File 2 elapsed time (mins):", elapsed_mins2)

# Compute total distance traveled for both files
dist1 = compute_total_distance(file1_readings)
print("File 1 total distance (m):", dist1)
dist2 = compute_total_distance(file2_readings)
print("File 2 total distance (m):", dist2)

# Compute average speed for both files
avg_speed1 = compute_average_speed(file1_readings)
print("File 1 average speed (knots):", avg_speed1)
avg_speed2 = compute_average_speed(file2_readings)
print("File 2 average speed (knots):", avg_speed2)
print(" ")