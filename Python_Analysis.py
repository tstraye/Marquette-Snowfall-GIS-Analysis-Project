# %% [markdown]
# # Analyzing the Snowfall Patterns During the December 28-29, 2025 Snowstorm in Marquette County, Michigan
# 
# ## Project Overview
# 
# This project will examine and analyze the snwofall observations that were collected during a severe snowstorm in Marquette County during December 28-29th, 2025. 
# 
# The analysis will explore the relationship between reported snowfall amounts, elevation, and relative distance from Lake Superior

# %%
#Import python libraries
import geopandas as gpd

import pandas as pandas

import numpy as np

import matplotlib.pyplot as plt

import rasterio

#Import Path for managing the file locations within the project
from pathlib import Path

#Confirm that the libraries loaded
print("All libraries loaded")

# %%
#Set project folder locations
project_folder = Path(r"C:\GIS\Marquette_Snowstorm_2025")

analysis_folder = project_folder / "Python Analysis"
data_folder = analysis_folder / "data"
output_folder = analysis_folder / "outputs"

gdb_path = (
    project_folder / "ArcGIS_Project" / "Marquette_Snowstorm_2025.gdb"
)

#Check that the project folders and geodatabase exist
print("Project folder exists:", project_folder.exists())
print("Geodatabase exists:", gdb_path.exists())

#Create an output folder if it doesn't already exist
output_folder.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Load and inspect GIS data

# %%
#List the feature classes and tables that are stored in the geodatabase
layers = gpd.list_layers(gdb_path)

print(layers)

# %%
#Load the county boundary feature class

county = gpd.read_file(
    gdb_path,
    layer = "tl_2025_us_county_ExportFeatures"
)

#Display the first five records
display(county.head())

#Display coordinate reference system
print("County CRS: ", county.crs)

print("Total county records:", len(county))

# %%
#select Marquette County
marquette_county = county[
    (county["STATEFP"].astype(str).str.zfill(2)=="26") & (county["COUNTYFP"].astype(str).str.zfill(3)=="103")
].copy()

#Display the selected county
display(marquette_county[["NAME", "STATEFP", "COUNTYFP", "GEOID"]])

#confirm that only 1 county was selected
print("Selected county records:", len(marquette_county))

# %%
#Load snowfall observations
snowfall_24hr = gpd.read_file(
    gdb_path,
    layer = "Marquette_24hr_Snowfall"
)

#display the first five records
display(snowfall_24hr.head())

print("Snowfall CRS: ", snowfall_24hr.crs)

print ("Original snowfall observations: ", len(snowfall_24hr))

# %%
#Load the snowfall points that contain extracted elevation values
snowfall_elevation = gpd.read_file(
    gdb_path,
    layer = "Marquette_Snowfall_Elevations"
)

display(snowfall_elevation.head())

print ("Elevation data CRS: ", snowfall_elevation.crs)

print("Original elevation observations: ", len(snowfall_elevation))

# %% [markdown]
# ## Filter and Prepare the Data

# %%
# Get geometry of Marquette County
marquette_geometry = marquette_county.geometry.iloc[0]

snowfall_24hr_projected = snowfall_24hr.to_crs(
    marquette_county.crs
)

#Keep only the snowfall points that intersect
snowfall_marquette = snowfall_24hr_projected[
    snowfall_24hr_projected.geometry.intersects(marquette_geometry)
].copy()

#Display the number of observations that are retained
print("Marquette County snowfall observations: ", len(snowfall_marquette))

# %%
#Filter the  points, and project them to the county boundary
snowfall_elevation_projected = snowfall_elevation.to_crs(
    marquette_county.crs
)

snowfall_marquette_elev = snowfall_elevation_projected [
    snowfall_elevation_projected.geometry.intersects(marquette_geometry)
].copy()

print(
    "Missing elevation values:",
    snowfall_marquette_elev["RASTERVALU"].isna().sum()
)

# %%
#Verify the snowfall and elevation records

station_names_match = (
    snowfall_marquette["Name"].reset_index(drop = True)
    .equals(
        snowfall_marquette_elev["Name"].reset_index(drop = True)
    )
)

point_locations_match = (
    snowfall_marquette.geometry.reset_index(drop = True)
    .equals(
        snowfall_marquette_elev.geometry.reset_index(drop = True)
    )
)

print("Station names match: ", station_names_match)
print("Point locations match: ", point_locations_match)

# %%
#Combine snowfall and elevation
analysis_data = snowfall_marquette.copy()

analysis_data["RASTERVALU"] = (
    snowfall_marquette_elev["RASTERVALU"].reset_index(drop=True)
)

display(analysis_data.head())

print ("Final analysis observations: ", len(analysis_data))

# %%
#Check data quality
analysis_data.info()

print(
    "Missing snowfall values: ", 
    analysis_data["Amount"].isna().sum()
)

#Count the missing elev. values
print(
    "Missing elevation values: ", 
    analysis_data["RASTERVALU"].isna().sum()
)

#Display the unique snowfall measurement units
print(
    "Snowfall measurement units: ", 
    analysis_data["Amount_Units"].unique()
)

# %% [markdown]
# ## Explore the Data

# %%
#Calculate the summary statistics
summary_statistics = analysis_data[
    ["Amount", "RASTERVALU"]
].describe()

#Display summary stats
display(summary_statistics)

# %%
#Histogram
plt.figure(figsize=(9, 6))

plt.hist(
    analysis_data["Amount"].dropna(),
    bins = 10,
    edgecolor = "black"
)

#format the chart
plt.title("Distribution of 24-Hour Snowfall in Marquette County, December 28-29 2025 Snowstorm")
plt.xlabel("Reported snowfall (inches)")
plt.ylabel("Number of Observations")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Relationship between elevation and snowfall

# %%
#Scatterplot of elevation and snowfall
plt.figure(figsize=(9, 6))

plt.scatter(
    analysis_data["RASTERVALU"],
    analysis_data["Amount"],
    alpha = 0.8
)

plt.title("Relationship Between Elevation and Snowfall")
plt.xlabel("DEM Elevation (meters)")
plt.ylabel("Reported Snowfall (inches)")

plt.tight_layout()
plt.show()

# %%
# Calculate elevation and snowfall correlation using all 28 observations.

# Calculate Pearson correlation using the corrected elevation data.
elevation_correlation = analysis_data_corrected[
    "RASTERVALU"
].corr(
    analysis_data_corrected["Amount"],
    method="pearson"
)

# Calculate R-squared.
elevation_r_squared = elevation_correlation ** 2

# Print the updated results.
print("Elevation and snowfall correlation (r):", elevation_correlation)
print("R-squared value:", elevation_r_squared)
print("Observations used:", analysis_data_corrected[["RASTERVALU", "Amount"]].dropna().shape[0])

# %% [markdown]
# ## Analyze Distance from Lake Superior

# %%
#List all feature classes and tables

layers = gpd.list_layers(gdb_path)

display(layers)

# %%
#Load the shoreline feature class from geodatabase
lake_shoreline = gpd.read_file(
    gdb_path,
    layer="Great_Lakes_Shoreline"
)

#Display first five shoreline records
display(lake_shoreline.head())

#Display shoreline crs
print("Shoreline CRS: ", lake_shoreline.crs)

#Display the shoreline geometry type
print("Geometry types: ", lake_shoreline.geometry.geom_type.unique())

#Display the number of shoreline features
print("Number of shoreline features: ", len(lake_shoreline))

# %%
#Project Marquette County into the shoreline coordinate system
marquette_projected = marquette_county.to_crs(
    lake_shoreline.crs
)

#Display the shoreline layers geographic extent
print("Shoreline layer bounds: ")
print(lake_shoreline.total_bounds)

#Display Marquette County's bounds
print("\nMarquette County Bounds: ")

# %%
# Select only features classified as water
water_features = lake_shoreline[
    lake_shoreline["feature"] == "Water"
].copy()

# Create a 50-kilometer buffer around Marquette County
marquette_buffer = marquette_projected.copy()
marquette_buffer["geometry"] = (
    marquette_buffer.geometry.buffer(50000)
)

# Find water polygons intersecting the buffer
nearby_water = water_features[
    water_features.geometry.intersects(
        marquette_buffer.geometry.iloc[0]
    )
].copy()

# Display the number of nearby water polygons
print("Nearby water polygons:", len(nearby_water))

# Calculate the area of each water polygon in square kilometers
nearby_water["Area_sq_km"] = (
    nearby_water.geometry.area / 1_000_000
)

# Display the nearby water features
display(
    nearby_water[
        ["feature", "Area_sq_km", "geometry"]
    ]
)

# %%
# Identify the largest nearby water polygon
# This represents Lake Superior
lake_superior = nearby_water.loc[
    nearby_water.geometry.area.idxmax()
]

# Convert the selected polygon into a GeoDataFrame
lake_superior = gpd.GeoDataFrame(
    [lake_superior],
    crs=nearby_water.crs
)

# Calculate the lake's area in square kilometers
lake_area_sq_km = (
    lake_superior.geometry.area.iloc[0] / 1_000_000
)

# Display the selected lake information
print("Selected lake: Lake Superior")
print("Lake area (square kilometers):", round(lake_area_sq_km, 2))

# Display the lake's geographic bounds
print("Lake Superior bounds:")
print(lake_superior.total_bounds)

# %%
# Project snowfall observations into the shoreline coordinate system
snowfall_distance = analysis_data.to_crs(
    lake_shoreline.crs
).copy()

# Extract the outside boundary of the Lake Superior water polygon
lake_shoreline_boundary = lake_superior.geometry.boundary.iloc[0]

# Calculate the shortest distance from each snowfall point
# to the Lake Superior shoreline, in meters
snowfall_distance["Distance_to_Lake_m"] = (
    snowfall_distance.geometry.distance(
        lake_shoreline_boundary
    )
)

# Convert distances from meters to kilometers
snowfall_distance["Distance_to_Lake_km"] = (
    snowfall_distance["Distance_to_Lake_m"] / 1000
)

# Display the station names, snowfall, and lake distances
display(
    snowfall_distance[
        ["Name", "Amount", "Distance_to_Lake_km"]
    ].head(10)
)

# Display the average distance from Lake Superior
print(
    "Average distance from Lake Superior (km):",
    round(snowfall_distance["Distance_to_Lake_km"].mean(), 2)
)

# %%
# Create a scatterplot comparing distance from Lake Superior
# with reported snowfall
plt.figure(figsize=(9, 6))

# Plot distance on the x-axis and snowfall on the y-axis
plt.scatter(
    snowfall_distance["Distance_to_Lake_km"],
    snowfall_distance["Amount"],
    alpha=0.8
)

# Add chart title and axis labels
plt.title("Relationship Between Distance from Lake Superior and Snowfall")
plt.xlabel("Distance from Lake Superior (km)")
plt.ylabel("Reported Snowfall (inches)")

# Display the chart
plt.tight_layout()
plt.show()

# %%
# Calculate the Pearson correlation between distance and snowfall
distance_correlation = snowfall_distance[
    "Distance_to_Lake_km"
].corr(
    snowfall_distance["Amount"],
    method="pearson"
)

# Calculate the coefficient of determination
distance_r_squared = distance_correlation ** 2

# Display the results
print("Distance and snowfall correlation (r):", distance_correlation)
print("Coefficient of determination (R-squared):", distance_r_squared)

# %%
# Create a table comparing the two relationships
correlation_results = pandas.DataFrame({
    "Variable": [
        "Elevation",
        "Distance from Lake Superior"
    ],
    "Pearson_Correlation": [
        elevation_correlation,
        distance_correlation
    ],
    "R_Squared": [
        elevation_r_squared,
        distance_r_squared
    ]
})

# Display the comparison table
display(correlation_results)

# %%
# Save the correlation comparison table as a CSV file
correlation_results.to_csv(
    output_folder / "Snowfall_Correlation_Results.csv",
    index=False
)

# Confirm that the file was saved
print("Correlation results exported successfully.")

# %%
# Remove the geometry column to create a regular CSV table
analysis_table = pandas.DataFrame(
    snowfall_distance.drop(columns="geometry")
)

# Save the cleaned observations as a CSV file
analysis_table.to_csv(
    output_folder / "Marquette_Snowfall_Analysis.csv",
    index=False
)

# Confirm that the file was saved
print("Analysis table exported successfully.")

# %%
# Save the spatial analysis dataset as a GeoPackage
snowfall_distance.to_file(
    output_folder / "Marquette_Snowfall_Analysis.gpkg",
    layer="Snowfall_Analysis",
    driver="GPKG"
)

# Confirm that the spatial file was saved
print("Spatial analysis data exported successfully.")

# %%
# Calculate descriptive statistics for snowfall, elevation,
# and distance from Lake Superior
final_statistics = snowfall_distance[
    ["Amount", "RASTERVALU", "Distance_to_Lake_km"]
].describe()

# Save the descriptive statistics as a CSV file
final_statistics.to_csv(
    output_folder / "Snowfall_Descriptive_Statistics.csv"
)

# Display the statistics
display(final_statistics)

# Confirm that the statistics were saved
print("Summary statistics exported successfully.")


# %%
# List all files saved in the Python outputs folder
output_files = list(output_folder.iterdir())

# Display each output file
for file in output_files:
    print(file.name)

# Display the total number of output files
print("\nTotal output files:", len(output_files))

# %% [markdown]
# ## Creation of Maps

# %%
#Import the plotting tools

import matplotlib.pyplot as plt

#Create a folder for the final map images
map_output_folder = project_folder / "Outputs" / "Maps"
map_output_folder.mkdir(parents = True, exist_ok = True)

#Make sure that the snowfall data and county boundary are in the same CRS
snowfall_map = analysis_data.to_crs(marquette_county.crs)
county_map = marquette_county.copy()

#Print information to verify the map datasets
print("Snowfall observations: ", len(snowfall_map))
print("County boundary features: ", len(county_map))
print("Map coordinates system: ", snowfall_map.crs)
print("map output folder: ", map_output_folder)

# %%
#Create the figure and map axes
fig, ax = plt.subplots(figsize=(11, 9))

#Draw the Marquette County Boundary
county_map.plot(
    ax=ax,
    facecolor = "whitesmoke",
    edgecolor="black",
    linewidth=1.5
)

#Plot snowfall observations using snowfall amounts
snowfall_map.plot(
    ax=ax,
    column="Amount",
    cmap="Blues",
    markersize = 65,
    edgecolor = "black",
    linewidth = 0.5,
    legend = True,
    legend_kwds={
        "label" : "Reported Snowfall (inches)"
,
"shrink" : 0.7
    }
)

#add map titles
ax.set_title (
    "Snowfall Distribution in Marquette County, Michigan\nDecember 28-29, 2025",
    fontsize = 15,
    fontweight = "bold",
    pad = 18
)

#Label axes
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitiude")

ax.set_aspect("equal")

plt.tight_layout()

plt.savefig(
    map_output_folder / "Map1_Snowfall_Distribution.png",
    dpi = 300,
    bbox_inches = "tight"
)

plt.show()

# %%

# Open the DEM and read a smaller version for faster plotting
with rasterio.open(dem_path) as dem:

    # Read the raster at reduced resolution for display
    dem_display = dem.read(
        1,
        out_shape=(2703, 2703),
        masked=True
    )

    # Get the geographic extent of the raster
    raster_extent = [
        dem.bounds.left,
        dem.bounds.right,
        dem.bounds.bottom,
        dem.bounds.top
    ]

# Reproject Lake Superior to match the DEM coordinate system
lake_superior_map = lake_superior.to_crs(snowfall_map.crs)

# Create the figure
fig, ax = plt.subplots(figsize=(12, 10))

# Draw the elevation raster as the background
raster_image = ax.imshow(
    dem_display,
    extent=raster_extent,
    cmap="terrain",
    origin="upper",
    zorder=1
)

# Add a colorbar for elevation
elevation_bar = fig.colorbar(
    raster_image,
    ax=ax,
    shrink=0.65,
    pad=0.02
)
elevation_bar.set_label("DEM Elevation (meters)")

# Draw Lake Superior in blue
lake_superior_map.plot(
    ax=ax,
    facecolor="deepskyblue",
    edgecolor="steelblue",
    alpha=0.8,
    zorder=2
)

# Draw the Marquette County boundary
county_map.boundary.plot(
    ax=ax,
    color="black",
    linewidth=1.5,
    zorder=3
)

# Plot snowfall observations using their reported amounts
snowfall_plot = ax.scatter(
    snowfall_map.geometry.x,
    snowfall_map.geometry.y,
    c=snowfall_map["Amount"],
    cmap="Blues",
    edgecolor="black",
    linewidth=0.6,
    s=65,
    zorder=4
)

# Add a colorbar for snowfall amounts
snowfall_bar = fig.colorbar(
    snowfall_plot,
    ax=ax,
    shrink=0.65,
    pad=0.10
)
snowfall_bar.set_label("Reported Snowfall (inches)")

# Keep the map focused on the DEM coverage
ax.set_xlim(raster_extent[0], raster_extent[1])
ax.set_ylim(raster_extent[2], raster_extent[3])

# Add the map title and axis labels
ax.set_title(
    "Elevation, Lake Superior, and Snowfall in Marquette County\n"
    "December 28–29, 2025",
    fontsize=15,
    fontweight="bold",
    pad=18
)

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

# Add a subtle coordinate grid
ax.grid(True, linestyle="--", alpha=0.25)


#Map annotations
# Label Lake Superior in the water area
ax.text(
    -87.35, 46.88,
    "Lake Superior",
    fontsize=12,
    fontweight="bold",
    color="white",
    ha="center",
    style="italic"
)

# Add a north arrow in the upper-left corner
ax.annotate(
    "N",
    xy=(0.06, 0.94),
    xytext=(0.06, 0.84),
    xycoords="axes fraction",
    textcoords="axes fraction",
    ha="center",
    fontsize=13,
    fontweight="bold",
    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5)
)

# Adjust the layout
plt.tight_layout()

# Save the map at high resolution
plt.savefig(
    map_output_folder / "Map1_Elevation_Lake_Snowfall.png",
    dpi=300,
    bbox_inches="tight"
)

# Display the completed map
plt.show()

# %%


# Keep only records with valid elevation and snowfall values
elevation_snowfall_data = analysis_data[
    ["RASTERVALU", "Amount"]
].dropna().copy()

# Remove any infinite values, if present
elevation_snowfall_data = elevation_snowfall_data[
    np.isfinite(elevation_snowfall_data["RASTERVALU"]) &
    np.isfinite(elevation_snowfall_data["Amount"])
]

# Display the number of usable observations
print("Original observations:", len(analysis_data))
print("Valid observations:", len(elevation_snowfall_data))
print("Excluded observations:", len(analysis_data) - len(elevation_snowfall_data))

# Display the cleaned data
display(elevation_snowfall_data)

# %%
# Create the corrected elevation vs. snowfall scatterplot using all 28 observations.

# Prepare elevation and snowfall values from the corrected dataset.
elevation_snowfall_data = analysis_data_corrected[
    ["RASTERVALU", "Amount"]
].dropna().copy()

elevation = elevation_snowfall_data["RASTERVALU"]
snowfall = elevation_snowfall_data["Amount"]

# Calculate the linear trendline.
trendline = np.polyfit(elevation, snowfall, 1)

# Generate coordinates for the trendline.
trendline_x = np.linspace(elevation.min(), elevation.max(), 100)
trendline_y = np.polyval(trendline, trendline_x)

# Calculate Pearson correlation and R-squared.
correlation = elevation.corr(snowfall)
r_squared = correlation ** 2

# Get the number of observations.
sample_size = len(elevation_snowfall_data)

# Create the figure.
fig, ax = plt.subplots(figsize=(10, 7))

# Plot the snowfall observations.
ax.scatter(
    elevation,
    snowfall,
    s=75,
    color="steelblue",
    edgecolor="black",
    alpha=0.85,
    label=f"Snowfall observations (n={sample_size})"
)

# Draw the trendline.
ax.plot(
    trendline_x,
    trendline_y,
    color="darkred",
    linewidth=2,
    label="Linear trendline"
)

# Display statistical results.
ax.text(
    0.05, 0.95,
    f"Pearson r = {correlation:.3f}\n"
    f"R² = {r_squared:.3f}\n"
    f"n = {sample_size}",
    transform=ax.transAxes,
    verticalalignment="top",
    bbox=dict(facecolor="white", edgecolor="gray", alpha=0.9),
    fontsize=11
)

# Add title and axis labels.
ax.set_title(
    "Relationship Between Elevation and Reported Snowfall\n"
    "Marquette County, Michigan | December 28–29, 2025",
    fontsize=14,
    fontweight="bold"
)

# Keep elevation units neutral until the DEM metadata is verified.
ax.set_xlabel("DEM Elevation (meters)")
ax.set_ylabel("Reported Snowfall (inches)")

# Add grid and legend.
ax.grid(True, linestyle="--", alpha=0.3)
ax.legend()

# Adjust the layout.
plt.tight_layout()

# Save the corrected figure.
plt.savefig(
    map_output_folder / "Map2_Elevation_vs_Snowfall.png",
    dpi=300,
    bbox_inches="tight"
)

# Display the figure and results.
plt.show()

print("Pearson correlation:", round(correlation, 3))
print("R-squared:", round(r_squared, 3))
print("Observations used:", sample_size)

# %%
# Reproject snowfall observations and Lake Superior to a coordinate system
# that uses meters, so distance calculations are meaningful.

snowfall_distance = snowfall_map.to_crs(epsg=26916)
lake_distance = lake_superior.to_crs(epsg=26916)

# Extract the Lake Superior shoreline boundary.
lake_boundary = lake_distance.geometry.union_all().boundary

# Display the coordinate systems and number of observations.
print("Snowfall CRS:", snowfall_distance.crs)
print("Lake CRS:", lake_distance.crs)
print("Snowfall observations:", len(snowfall_distance))

# %%
# Calculate the distance from each snowfall observation
# to the nearest point on the Lake Superior shoreline.
# GeoPandas/Shapely distances are returned in meters.

snowfall_distance["Distance_to_Lake_m"] = (
    snowfall_distance.geometry.distance(lake_boundary)
)

# Convert meters to kilometers for easier interpretation.
snowfall_distance["Distance_to_Lake_km"] = (
    snowfall_distance["Distance_to_Lake_m"] / 1000
)

# Display the calculated distances.
print("Distance calculations complete!")
print(
    snowfall_distance[
        ["Amount", "Distance_to_Lake_km"]
    ].head(10)
)

# %%
# Calculate summary statistics for distance to Lake Superior.
# These help us understand how far the snowfall observations
# are distributed from the shoreline.

distance_summary = snowfall_distance[
    "Distance_to_Lake_km"
].describe()

print("Distance to Lake Superior (kilometers):")
print(distance_summary)

# Identify the closest and farthest snowfall observations.
print(
    "\nClosest observation:",
    round(snowfall_distance["Distance_to_Lake_km"].min(), 2),
    "km"
)

print(
    "Farthest observation:",
    round(snowfall_distance["Distance_to_Lake_km"].max(), 2),
    "km"
)

# %%

# Project the Marquette County boundary to the same CRS
# used for Lake Superior and the snowfall observation points.

county_distance = marquette_county.to_crs(epsg=26916).copy()

# Confirm all three layers use the same coordinate system.
print("County CRS:", county_distance.crs)
print("Lake CRS:", lake_distance.crs)
print("Snowfall CRS:", snowfall_distance.crs)

# Confirm the county boundary was loaded.
print("County features:", len(county_distance))


# %%
# Create a closer view of Marquette County and nearby Lake Superior.

fig, ax = plt.subplots(figsize=(12, 10))

# Plot Lake Superior.
lake_distance.plot(
    ax=ax,
    color="lightblue",
    edgecolor="steelblue",
    linewidth=0.8,
    zorder=1
)

# Plot the county boundary.
county_distance.boundary.plot(
    ax=ax,
    color="black",
    linewidth=1.5,
    zorder=2
)

# Plot snowfall observations colored by distance to the lake.
snowfall_distance.plot(
    ax=ax,
    column="Distance_to_Lake_km",
    cmap="viridis",
    markersize=65,
    edgecolor="black",
    linewidth=0.6,
    legend=True,
    legend_kwds={
        "label": "Distance to Lake Superior (km)",
        "shrink": 0.7
    },
    zorder=3
)

# Set the map extent using the county boundary, with extra space
# to show the nearby Lake Superior shoreline.
minx, miny, maxx, maxy = county_distance.total_bounds

ax.set_xlim(minx - 10000, maxx + 10000)
ax.set_ylim(miny - 5000, maxy + 15000)

# Add title and clean up the map.
ax.set_title(
    "Snowfall Observation Distance from Lake Superior\n"
    "Marquette County, Michigan | December 28–29, 2025",
    fontsize=14,
    fontweight="bold"
)

ax.set_axis_off()
plt.tight_layout()

# Save the zoomed-in map.
map3_path = map_output_folder / "Map3_Distance_from_Lake_Superior.png"
plt.savefig(map3_path, dpi=300, bbox_inches="tight")

plt.show()

print("Map saved to:", map3_path)

# %%
# Prepare distance and snowfall values for the scatterplot.
# Remove any missing or infinite values before calculating the trendline.

distance_snowfall_data = snowfall_distance[
    ["Distance_to_Lake_km", "Amount"]
].dropna().copy()

distance_snowfall_data = distance_snowfall_data[
    np.isfinite(distance_snowfall_data["Distance_to_Lake_km"]) &
    np.isfinite(distance_snowfall_data["Amount"])
]

# Define the x and y variables.
distance = distance_snowfall_data["Distance_to_Lake_km"]
snowfall = distance_snowfall_data["Amount"]

# Calculate the linear trendline and correlation.
trendline = np.polyfit(distance, snowfall, 1)
trendline_function = np.poly1d(trendline)

correlation = np.corrcoef(distance, snowfall)[0, 1]
r_squared = correlation ** 2

sample_size = len(distance_snowfall_data)

# Create the scatterplot.
fig, ax = plt.subplots(figsize=(10, 7))

ax.scatter(
    distance,
    snowfall,
    color="royalblue",
    edgecolor="black",
    s=65,
    label=f"Snowfall observations (n={sample_size})"
)

# Add the linear trendline.
x_line = np.linspace(distance.min(), distance.max(), 100)
ax.plot(
    x_line,
    trendline_function(x_line),
    color="red",
    linewidth=2,
    label="Linear trendline"
)

# Add correlation statistics to the plot.
ax.text(
    0.05, 0.95,
    f"Pearson r = {correlation:.3f}\nR² = {r_squared:.3f}\nn = {sample_size}",
    transform=ax.transAxes,
    verticalalignment="top",
    bbox=dict(facecolor="white", alpha=0.8)
)

# Add labels and title.
ax.set_title(
    "Snowfall Amount versus Distance from Lake Superior\n"
    "Marquette County, Michigan | December 28–29, 2025",
    fontsize=13,
    fontweight="bold"
)

ax.set_xlabel("Distance from Lake Superior (km)")
ax.set_ylabel("Reported 24-hour Snowfall (inches)")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()

# Save the scatterplot.
distance_plot_path = map_output_folder / "Map4_Distance_vs_Snowfall.png"
plt.savefig(distance_plot_path, dpi=300, bbox_inches="tight")

plt.show()

print("Pearson correlation:", round(correlation, 3))
print("R-squared:", round(r_squared, 3))
print("Observations used:", sample_size)
print("Plot saved to:", distance_plot_path)

# %%
# Create and save a histogram showing the distribution of snowfall amounts

import matplotlib.pyplot as plt
import os

# Set the output folder for project maps
maps_folder = r"C:\GIS\Marquette_Snowstorm_2025\Outputs\Maps"

# Extract valid snowfall amounts from the Marquette County dataset
snowfall_amounts = analysis_data["Amount"].dropna()

# Create the histogram
plt.figure(figsize=(9, 6))
plt.hist(snowfall_amounts, bins=8, edgecolor="black")

# Add titles and axis labels
plt.title("Distribution of Reported Snowfall in Marquette County")
plt.xlabel("Reported Snowfall (inches)")
plt.ylabel("Number of Observations")

# Add a light grid for readability
plt.grid(axis="y", alpha=0.3)

# Save the figure
histogram_path = os.path.join(
    maps_folder, "Map2_Snowfall_Distribution.png"
)

plt.savefig(histogram_path, dpi=300, bbox_inches="tight")

# Display the histogram
plt.show()

# Confirm the saved file location
print("Histogram saved to:", histogram_path)


# %%
# Check how many snowfall observations have valid elevation values
print("Total snowfall observations:", len(analysis_data))

print("\nElevation values available:")
print(analysis_data["RASTERVALU"].notna().value_counts())

# Display observations with missing elevation values
missing_elevation = analysis_data[
    analysis_data["RASTERVALU"].isna()
]

print("\nObservations missing elevation:")
display(missing_elevation[["Amount", "geometry"]])

# Display the observations with valid elevation values
valid_elevation = analysis_data[
    analysis_data["RASTERVALU"].notna()
]

print("\nObservations with valid elevation:", len(valid_elevation))

# %%



