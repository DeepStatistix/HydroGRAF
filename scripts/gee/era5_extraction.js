// ============================================================
// HydroGRAF – ERA5 Data Extraction using Google Earth Engine
// ============================================================

// --------------------------
// 1. Station locations
// --------------------------
var stations = ee.FeatureCollection([
  ee.Feature(ee.Geometry.Point([74.91, 34.01]), {name: 'Kadlabal'}),
  ee.Feature(ee.Geometry.Point([75.35, 33.74]), {name: 'Panchalthan'}),
  ee.Feature(ee.Geometry.Point([75.15, 33.73]), {name: 'Danter_Aripath'}),
  ee.Feature(ee.Geometry.Point([75.26, 34.09]), {name: 'Pahalgham'}),
  ee.Feature(ee.Geometry.Point([75.36, 33.56]), {name: 'Wayiloo'}),
  ee.Feature(ee.Geometry.Point([74.64, 34.25]), {name: 'Asham'}),
  ee.Feature(ee.Geometry.Point([75.13, 33.74]), {name: 'Khanbal'}),
  ee.Feature(ee.Geometry.Point([74.82, 34.07]), {name: 'Munshibagh'}),
  ee.Feature(ee.Geometry.Point([74.77, 34.11]), {name: 'Sangam'}),
  ee.Feature(ee.Geometry.Point([74.35, 34.21]), {name: 'Baramulla'}),
  ee.Feature(ee.Geometry.Point([74.47, 34.28]), {name: 'Sopore'})
]);


// --------------------------
// 2. Load ERA5-Land hourly dataset
// --------------------------
var era5 = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
  .select([
    'total_precipitation_hourly',
    'snowfall',
    'snowmelt',
    'temperature_2m',
    'runoff_hourly'
  ]);


// --------------------------
// 3. Convert hourly → daily
// --------------------------
function hourlyToDaily(year){

  var start = ee.Date.fromYMD(year, 1, 1);
  var end   = start.advance(1, 'year');

  var era5Year = era5.filterDate(start, end);

  var era5Daily = era5Year.map(function(img){
    return img.set('date', img.date().format('YYYY-MM-dd'));
  });

  var dates = era5Daily.aggregate_array('date').distinct();

  var dailyImages = ee.ImageCollection.fromImages(
    dates.map(function(d){
      d = ee.String(d);

      var daily = era5Daily.filter(ee.Filter.eq('date', d));

      var reduced = daily.reduce(
        ee.Reducer.mean().combine(ee.Reducer.sum(), '', true)
      );

      return reduced.set('date', d);
    })
  );

  return dailyImages;
}


// --------------------------
// 4. Export daily data
// --------------------------
var startYear = 2006;
var endYear   = 2025;

for (var y = startYear; y <= endYear; y++){

  var dailyImages = hourlyToDaily(y);

  var dailyStats = dailyImages.map(function(img){
    return img.reduceRegions({
      collection: stations,
      reducer: ee.Reducer.mean(),
      scale: 1000
    }).map(function(f){
      return f.set('date', img.get('date'));
    });
  }).flatten();

  Export.table.toDrive({
    collection: dailyStats,
    description: 'ERA5_Stations_Daily_' + y,
    folder: 'ERA5_Stations',
    fileFormat: 'CSV'
  });
}