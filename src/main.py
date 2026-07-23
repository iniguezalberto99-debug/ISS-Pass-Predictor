from datetime import datetime, timedelta, timezone

import matplotlib.pyplot as plt
import numpy as np
from skyfield.api import load, wgs84


def main() -> None:
    # 1. Create Skyfield time system
    timescale = load.timescale()

    # 2. Download current ISS orbital data
    tle_url = (
        "https://celestrak.org/NORAD/elements/"
        "gp.php?CATNR=25544&FORMAT=TLE"
    )

    satellites = load.tle_file(tle_url, reload=True)

    if not satellites:
        raise RuntimeError("No satellite data was downloaded.")

    iss = satellites[0]

    # 3. Define ground station: Berlin
    berlin = wgs84.latlon(
        latitude_degrees=52.52,
        longitude_degrees=13.405,
        elevation_m=40,
    )

    # 4. Define prediction period
    start_datetime = datetime.now(timezone.utc)
    end_datetime = start_datetime + timedelta(days=3)

    start_time = timescale.from_datetime(start_datetime)
    end_time = timescale.from_datetime(end_datetime)

    # 5. Find ISS pass events above 10 degrees
    event_times, event_types = iss.find_events(
        berlin,
        start_time,
        end_time,
        altitude_degrees=10.0,
    )

    event_names = {
        0: "AOS / rises above 10°",
        1: "Maximum elevation",
        2: "LOS / falls below 10°",
    }

    print(f"Satellite: {iss.name}")
    print(f"TLE epoch: {iss.epoch.utc_strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print("\nPass events over Berlin:\n")

    for event_time, event_type in zip(event_times, event_types):
        print(
            event_time.utc_strftime("%Y-%m-%d %H:%M:%S UTC"),
            "-",
            event_names[event_type],
        )

    # 6. Use the first full pass: AOS, MAX, LOS
    if len(event_times) < 3:
        raise RuntimeError("Not enough pass events found.")

    aos_time = event_times[0]
    max_time = event_times[1]
    los_time = event_times[2]

    # 7. Create many time samples between AOS and LOS
    sample_count = 200
    tt_values = np.linspace(aos_time.tt, los_time.tt, sample_count)
    pass_times = timescale.tt_jd(tt_values)

    # 8. Compute topocentric position as seen from Berlin
    topocentric = (iss - berlin).at(pass_times)
    altitude, azimuth, distance = topocentric.altaz()

    # 9. Convert times for plotting
    plot_times = pass_times.utc_datetime()

    # 10. Make elevation plot
    plt.figure(figsize=(10, 5))
    plt.plot(plot_times, altitude.degrees)
    plt.axhline(10, linestyle="--", label="10° minimum elevation")
    plt.axvline(aos_time.utc_datetime(), linestyle="--", label="AOS")
    plt.axvline(max_time.utc_datetime(), linestyle="--", label="Max elevation")
    plt.axvline(los_time.utc_datetime(), linestyle="--", label="LOS")

    plt.xlabel("Time (UTC)")
    plt.ylabel("Elevation (degrees)")
    plt.title(f"ISS Pass Over Berlin")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    # 10. Make azimuth plot
    plt.figure(figsize=(10, 5))
    plt.plot(plot_times, azimuth.degrees)
    plt.axvline(aos_time.utc_datetime(), linestyle="--", label="AOS")
    plt.axvline(max_time.utc_datetime(), linestyle="--", label="Max elevation")
    plt.axvline(los_time.utc_datetime(), linestyle="--", label="LOS")

    plt.xlabel("Time (UTC)")
    plt.ylabel("Azimuth (degrees)")
    plt.title("ISS Azimuth Over Time (Berlin)")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()


    plt.figure(figsize=(10, 5))
    plt.plot(plot_times, distance.km)

    plt.axvline(aos_time.utc_datetime(), linestyle="--", label="AOS")
    plt.axvline(max_time.utc_datetime(), linestyle="--", label="Max elevation")
    plt.axvline(los_time.utc_datetime(), linestyle="--", label="LOS")

    plt.xlabel("Time (UTC)")
    plt.ylabel("Distance to ISS (km)")
    plt.title("ISS Distance From Berlin During Pass")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.figure(figsize=(8, 6))
    plt.plot(azimuth.degrees, altitude.degrees)

    plt.scatter(
        azimuth.degrees[0],
        altitude.degrees[0],
        label="AOS",
    )

    plt.scatter(
        azimuth.degrees[-1],
        altitude.degrees[-1],
        label="LOS",
    )

    max_index = altitude.degrees.argmax()

    plt.scatter(
        azimuth.degrees[max_index],
        altitude.degrees[max_index],
        label="Maximum elevation",
    )

    plt.xlabel("Azimuth (degrees)")
    plt.ylabel("Elevation (degrees)")
    plt.title("ISS Path Across the Sky From Berlin")
    plt.xlim(0, 360)
    plt.ylim(0, 90)
    plt.legend()
    plt.grid()
    plt.tight_layout()

    azimuth_radians = np.deg2rad(azimuth.degrees)

    # Invert elevation:
    # 90° elevation becomes the center
    # 0° elevation becomes the outer edge
    radial_distance = 90 - altitude.degrees

    plt.figure(figsize=(8, 8))
    axis = plt.subplot(111, polar=True)

    axis.plot(azimuth_radians, radial_distance)
    axis.scatter(
        azimuth_radians[0],
        radial_distance[0],
        label="AOS",
    )
    axis.scatter(
        azimuth_radians[-1],
        radial_distance[-1],
        label="LOS",
    )

    axis.set_theta_zero_location("N")
    axis.set_theta_direction(-1)
    axis.set_rlim(90, 0)

    axis.set_title("ISS Sky Track From Berlin")
    axis.legend()

    #Variation Rate Plot
    time_seconds = np.array(
        [
            (time - plot_times[0]).total_seconds()
            for time in plot_times
        ]
    )

    azimuth_rate = np.gradient(azimuth.degrees, time_seconds)
    elevation_rate = np.gradient(altitude.degrees, time_seconds)

    plt.figure(figsize=(10, 5))
    plt.plot(plot_times, elevation_rate)
    plt.xlabel("Time (UTC)")
    plt.ylabel("Elevation rate (degrees/s)")
    plt.title("Required Elevation Rotor Speed")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    
if __name__ == "__main__":
    main()