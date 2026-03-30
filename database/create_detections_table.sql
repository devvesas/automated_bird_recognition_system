-- Create detections table in Azure SQL Database
-- This table stores bird detection information from feeder cameras

CREATE TABLE detections (
    -- Detection ID as primary key
    id INT IDENTITY(1,1) PRIMARY KEY,
    
    -- Detection class/category (bird species, etc.)
    class INT NOT NULL,
    
    -- Confidence score of the detection (0.0 to 1.0)
    confidence FLOAT NOT NULL,
    
    -- Timestamp when detection occurred
    timestamp DATETIME2 NOT NULL DEFAULT GETUTCDATE(),
    
    -- Unique identifier for the feeder
    feederID UNIQUEIDENTIFIER NOT NULL,
    
    -- Image filename: GUID (36) + underscore (1) + YYYY-MM-DD (10) + buffer (10) + extension (5) = ~62 chars
    -- Adding buffer for safety, setting to 100
    imageName NVARCHAR(100) NOT NULL,
    
    -- Bounding box coordinates (top-left and bottom-right corners)
    x1 FLOAT NULL,
    y1 FLOAT NULL,
    x2 FLOAT NULL,
    y2 FLOAT NULL,
    
    -- Unique constraint to prevent duplicate detections (idempotency)
    CONSTRAINT UQ_Detections UNIQUE (imageName, class, x1, y1, x2, y2),
    
    -- Indexes for common query patterns
    INDEX IX_detections_timestamp (timestamp DESC),
    INDEX IX_detections_feederID (feederID),
    INDEX IX_detections_class (class)
);
GO

-- Add table description
EXEC sp_addextendedproperty 
    @name = N'MS_Description', 
    @value = N'Stores bird detection events from feeder cameras',
    @level0type = N'SCHEMA', @level0name = 'dbo',
    @level1type = N'TABLE', @level1name = 'detections';
GO
