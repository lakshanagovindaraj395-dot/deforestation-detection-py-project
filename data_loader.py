"""
data_loader.py
Download REAL satellite data from Google Earth Engine.
Sign up free at: https://earthengine.google.com/
Then run: earthengine authenticate
"""

import ee


def init_earth_engine():
    ee.Initialize()


def get_sentinel_image(lat, lon, start_date, end_date):
    """
    Get a cloud-free Sentinel-2 image for a location and date range.
    Returns RED (B4) and NIR (B8) bands needed for NDVI.
    """
    point = ee.Geometry.Point([lon, lat])
    region = point.buffer(2000).bounds()  # 2km area

    collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                  .filterBounds(point)
                  .filterDate(start_date, end_date)
                  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
                  .sort('CLOUDY_PIXEL_PERCENTAGE'))

    image = collection.first()
    # B4 = Red, B8 = Near Infrared
    return image.select(['B4', 'B8']), region


# Example usage:
# init_earth_engine()
# img_2020, region = get_sentinel_image(-3.46, -62.21, '2020-01-01', '2020-03-01')
# img_2024, _      = get_sentinel_image(-3.46, -62.21, '2024-01-01', '2024-03-01')
# (Amazon rainforest coordinates above!)