-- =====================================================================
-- Insert Detection Class Names (English, Finnish, Swedish)
-- =====================================================================
--
-- Populates the detection_classes table with bird/animal species names
-- in three languages. Class IDs match the YOLO model output (0-27).
--
-- Safe to re-run: deletes existing rows before inserting.
-- =====================================================================

DELETE FROM dbo.detection_classes;
GO

INSERT INTO dbo.detection_classes (class_id, language_code, class_name) VALUES
-- 0: Bluethroat
(0, 'en', N'Bluethroat'),
(0, 'fi', N'Sinirinta'),
(0, 'sv', N'Blåhake'),

-- 1: Bohemian Waxwing
(1, 'en', N'Bohemian Waxwing'),
(1, 'fi', N'Tilhi'),
(1, 'sv', N'Sidensvans'),

-- 2: Brambling
(2, 'en', N'Brambling'),
(2, 'fi', N'Järripeippo'),
(2, 'sv', N'Bergfink'),

-- 3: Common Chaffinch
(3, 'en', N'Common Chaffinch'),
(3, 'fi', N'Peippo'),
(3, 'sv', N'Bofink'),

-- 4: Common Redstart
(4, 'en', N'Common Redstart'),
(4, 'fi', N'Leppälintu'),
(4, 'sv', N'Rödstjärt'),

-- 5: Common Rosefinch
(5, 'en', N'Common Rosefinch'),
(5, 'fi', N'Punavarpunen'),
(5, 'sv', N'Rosenfink'),

-- 6: Common Wood-Pigeon
(6, 'en', N'Common Wood-Pigeon'),
(6, 'fi', N'Sepelkyyhky'),
(6, 'sv', N'Ringduva'),

-- 7: Eurasian Blackbird
(7, 'en', N'Eurasian Blackbird'),
(7, 'fi', N'Mustarastas'),
(7, 'sv', N'Koltrast'),

-- 8: Eurasian Blue Tit
(8, 'en', N'Eurasian Blue Tit'),
(8, 'fi', N'Sinitiainen'),
(8, 'sv', N'Blåmes'),

-- 9: Eurasian Bullfinch
(9, 'en', N'Eurasian Bullfinch'),
(9, 'fi', N'Punatulkku'),
(9, 'sv', N'Domherre'),

-- 10: Eurasian Jackdaw
(10, 'en', N'Eurasian Jackdaw'),
(10, 'fi', N'Naakka'),
(10, 'sv', N'Kaja'),

-- 11: Eurasian Jay
(11, 'en', N'Eurasian Jay'),
(11, 'fi', N'Närhi'),
(11, 'sv', N'Nötskrika'),

-- 12: Eurasian Magpie
(12, 'en', N'Eurasian Magpie'),
(12, 'fi', N'Harakka'),
(12, 'sv', N'Skata'),

-- 13: Eurasian Siskin
(13, 'en', N'Eurasian Siskin'),
(13, 'fi', N'Vihervarpunen'),
(13, 'sv', N'Grönsiska'),

-- 14: Eurasian Tree Sparrow
(14, 'en', N'Eurasian Tree Sparrow'),
(14, 'fi', N'Pikkuvarpunen'),
(14, 'sv', N'Pilfink'),

-- 15: European Goldfinch
(15, 'en', N'European Goldfinch'),
(15, 'fi', N'Tikli'),
(15, 'sv', N'Steglits'),

-- 16: European Greenfinch
(16, 'en', N'European Greenfinch'),
(16, 'fi', N'Viherpeippo'),
(16, 'sv', N'Grönfink'),

-- 17: European Robin
(17, 'en', N'European Robin'),
(17, 'fi', N'Punarinta'),
(17, 'sv', N'Rödhake'),

-- 18: European Starling
(18, 'en', N'European Starling'),
(18, 'fi', N'Kottarainen'),
(18, 'sv', N'Stare'),

-- 19: Great Spotted Woodpecker
(19, 'en', N'Great Spotted Woodpecker'),
(19, 'fi', N'Käpytikka'),
(19, 'sv', N'Större hackspett'),

-- 20: Great Tit
(20, 'en', N'Great Tit'),
(20, 'fi', N'Talitiainen'),
(20, 'sv', N'Talgoxe'),

-- 21: Hooded Crow
(21, 'en', N'Hooded Crow'),
(21, 'fi', N'Varis'),
(21, 'sv', N'Kråka'),

-- 22: House Sparrow
(22, 'en', N'House Sparrow'),
(22, 'fi', N'Varpunen'),
(22, 'sv', N'Gråsparv'),

-- 23: Red Squirrel
(23, 'en', N'Red Squirrel'),
(23, 'fi', N'Orava'),
(23, 'sv', N'Ekorre'),

-- 24: Redpoll
(24, 'en', N'Redpoll'),
(24, 'fi', N'Urpiainen'),
(24, 'sv', N'Gråsiska'),

-- 25: White Wagtail
(25, 'en', N'White Wagtail'),
(25, 'fi', N'Västäräkki'),
(25, 'sv', N'Sädesärla'),

-- 26: Willow Tit
(26, 'en', N'Willow Tit'),
(26, 'fi', N'Hömötiainen'),
(26, 'sv', N'Talltita'),

-- 27: Yellowhammer
(27, 'en', N'Yellowhammer'),
(27, 'fi', N'Keltasirkku'),
(27, 'sv', N'Gulsparv');
GO

PRINT 'Inserted detection class names for 28 classes in 3 languages (84 rows total)';
GO
