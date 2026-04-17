-- One-Hot Encoding for census
ALTER TABLE census ADD COLUMN "HTYPE_Household" INTEGER;
ALTER TABLE census ADD COLUMN "HTYPE_Institutional facilities" INTEGER;
ALTER TABLE census ADD COLUMN "HTYPE_Noninstitutional facilities" INTEGER;

ALTER TABLE census ADD COLUMN "AGE_Under 5 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_5 to 9 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_10 to 14 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_15 to 17 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_18 and 19 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_20 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_21 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_22 to 24 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_25 to 29 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_30 to 34 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_35 to 39 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_40 to 44 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_45 to 49 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_50 to 54 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_55 to 59 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_60 and 61 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_62 to 64 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_65 and 66 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_67 to 69 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_70 to 74 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_75 to 79 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_80 to 84 years" INTEGER;
ALTER TABLE census ADD COLUMN "AGE_85 years and over" INTEGER;

ALTER TABLE census ADD COLUMN "ETHN_Not Hispanic or Latino" INTEGER;
ALTER TABLE census ADD COLUMN "ETHN_Hispanic or Latino" INTEGER;

ALTER TABLE census ADD COLUMN "RACE_White alone" INTEGER;
ALTER TABLE census ADD COLUMN "RACE_Black or African American alone" INTEGER;
ALTER TABLE census ADD COLUMN "RACE_American Indian and Alaska Native alone" INTEGER;
ALTER TABLE census ADD COLUMN "RACE_Asian alone" INTEGER;
ALTER TABLE census ADD COLUMN "RACE_Native Hawaiian and Other Pacific Islander alone" INTEGER;
ALTER TABLE census ADD COLUMN "RACE_Some Other Race alone" INTEGER;
ALTER TABLE census ADD COLUMN "RACE_Two or More Races" INTEGER;

ALTER TABLE census ADD COLUMN "SEX_Male" INTEGER;
ALTER TABLE census ADD COLUMN "SEX_Female" INTEGER;

UPDATE census SET
  "HTYPE_Household" = CASE WHEN HTYPE = 1 THEN 1 ELSE 0 END,
  "HTYPE_Institutional facilities" = CASE WHEN HTYPE = 2 THEN 1 ELSE 0 END,
  "HTYPE_Noninstitutional facilities" = CASE WHEN HTYPE = 3 THEN 1 ELSE 0 END,

  "AGE_Under 5 years" = CASE WHEN AGE = 1 THEN 1 ELSE 0 END,
  "AGE_5 to 9 years" = CASE WHEN AGE = 2 THEN 1 ELSE 0 END,
  "AGE_10 to 14 years" = CASE WHEN AGE = 3 THEN 1 ELSE 0 END,
  "AGE_15 to 17 years" = CASE WHEN AGE = 4 THEN 1 ELSE 0 END,
  "AGE_18 and 19 years" = CASE WHEN AGE = 5 THEN 1 ELSE 0 END,
  "AGE_20 years" = CASE WHEN AGE = 6 THEN 1 ELSE 0 END,
  "AGE_21 years" = CASE WHEN AGE = 7 THEN 1 ELSE 0 END,
  "AGE_22 to 24 years" = CASE WHEN AGE = 8 THEN 1 ELSE 0 END,
  "AGE_25 to 29 years" = CASE WHEN AGE = 9 THEN 1 ELSE 0 END,
  "AGE_30 to 34 years" = CASE WHEN AGE = 10 THEN 1 ELSE 0 END,
  "AGE_35 to 39 years" = CASE WHEN AGE = 11 THEN 1 ELSE 0 END,
  
  "AGE_40 to 44 years" = CASE WHEN AGE = 12 THEN 1 ELSE 0 END,
  "AGE_45 to 49 years" = CASE WHEN AGE = 13 THEN 1 ELSE 0 END,
  "AGE_50 to 54 years" = CASE WHEN AGE = 14 THEN 1 ELSE 0 END,
  "AGE_55 to 59 years" = CASE WHEN AGE = 15 THEN 1 ELSE 0 END,
  "AGE_60 and 61 years" = CASE WHEN AGE = 16 THEN 1 ELSE 0 END,
  "AGE_62 to 64 years" = CASE WHEN AGE = 17 THEN 1 ELSE 0 END,
  "AGE_65 and 66 years" = CASE WHEN AGE = 18 THEN 1 ELSE 0 END,
  "AGE_67 to 69 years" = CASE WHEN AGE = 19 THEN 1 ELSE 0 END,
  "AGE_70 to 74 years" = CASE WHEN AGE = 20 THEN 1 ELSE 0 END,
  "AGE_75 to 79 years" = CASE WHEN AGE = 21 THEN 1 ELSE 0 END,
  "AGE_80 to 84 years" = CASE WHEN AGE = 22 THEN 1 ELSE 0 END,
  "AGE_85 years and over" = CASE WHEN AGE = 23 THEN 1 ELSE 0 END,

  "ETHN_Not Hispanic or Latino" = CASE WHEN ETHN = 1 THEN 1 ELSE 0 END,
  "ETHN_Hispanic or Latino" = CASE WHEN ETHN = 2 THEN 1 ELSE 0 END,

  "RACE_White alone" = CASE WHEN RACE = 1 THEN 1 ELSE 0 END,
  "RACE_Black or African American alone" = CASE WHEN RACE = 2 THEN 1 ELSE 0 END,
  "RACE_American Indian and Alaska Native alone" = CASE WHEN RACE = 3 THEN 1 ELSE 0 END,
  "RACE_Asian alone" = CASE WHEN RACE = 4 THEN 1 ELSE 0 END,
  "RACE_Native Hawaiian and Other Pacific Islander alone" = CASE WHEN RACE = 5 THEN 1 ELSE 0 END,
  "RACE_Some Other Race alone" = CASE WHEN RACE = 6 THEN 1 ELSE 0 END,
  "RACE_Two or More Races" = CASE WHEN RACE = 7 THEN 1 ELSE 0 END,

  "SEX_Male" = CASE WHEN SEX = 1 THEN 1 ELSE 0 END,
  "SEX_Female" = CASE WHEN SEX = 2 THEN 1 ELSE 0 END;

ALTER TABLE census DROP HTYPE;
ALTER TABLE census DROP AGE;
ALTER TABLE census DROP ETHN;
ALTER TABLE census DROP RACE;
ALTER TABLE census DROP SEX;

-- Adding UID to census
ALTER TABLE census ADD COLUMN UID TEXT; 
WITH ranked AS ( 
    SELECT ROWID, 
           CAST(CAST(LocationID AS INTEGER) AS TEXT) 
           || CAST(ROW_NUMBER() OVER (PARTITION BY LocationID ORDER BY ROWID) AS TEXT) 
           AS new_uid
    FROM census 
) 
UPDATE census 
SET UID = ranked.new_uid 
FROM ranked 
WHERE census.ROWID = ranked.ROWID;

-- Adding UID to places
ALTER TABLE places_synthetic ADD COLUMN UID TEXT; 
WITH ranked AS ( 
    SELECT ROWID, 
           CAST(CAST(LocationID AS INTEGER) AS TEXT) 
           || CAST(ROW_NUMBER() OVER (PARTITION BY LocationID ORDER BY ROWID) AS TEXT) 
           AS new_uid
    FROM places_synthetic 
) 
UPDATE places_synthetic 
SET UID = ranked.new_uid 
FROM ranked 
WHERE places_synthetic.ROWID = ranked.ROWID;

-- Creating full synthetic dataset
CREATE TABLE synthetic_full AS
SELECT * FROM places_synthetic p
INNER JOIN census c ON p.UID = c.UID;

-- Adding target column to dataset
ALTER TABLE synthetic_full
ADD is_urban INT;

UPDATE synthetic_full
SET is_urban = p.is_urban
FROM pred AS p
WHERE synthetic_full.LocationID = p.LocationID;
