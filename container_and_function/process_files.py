"""
Azure Batch Inference Pipeline for Bird Detection

Processes images from Azure Blob Storage using Detectron2 (Faster R-CNN R50-FPN),
writes detections to Azure SQL Database, and manages blob state transitions.
"""

import os
import sys
import logging
import tempfile
import time
import uuid
from datetime import datetime
from typing import Optional, Iterator
from dataclasses import dataclass

import pyodbc
from azure.storage.blob import BlobServiceClient, ContainerClient
from azure.identity import DefaultAzureCredential
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
import cv2

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Verbosity control for Azure SDK logging
# Level 1 (default): Silence verbose HTTP headers from Azure SDK
# Level 2: Show all Azure SDK debug output
VERBOSITY_LEVEL = int(os.environ.get("VERBOSITY_LEVEL", "1"))
if VERBOSITY_LEVEL < 2:
    # Silence Azure SDK HTTP logging (x-ms-creation-time, Content-Range, etc.)
    logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)
    logging.getLogger("azure.storage").setLevel(logging.WARNING)

# Constants
MAX_IMAGES_PER_RUN = 50
NUM_CLASSES = 28
DEFAULT_SCORE_THRESH = 0.5
MIN_SIZE_TEST = 800
MAX_SIZE_TEST = 1333
DB_MAX_RETRIES = 5
DB_RETRY_DELAY_BASE = 2  # seconds, exponential backoff


@dataclass
class Config:
    """Configuration loaded from environment variables."""

    storage_account_name: str
    bird_images_container: str
    processed_container: str
    failed_container: str
    max_images_per_run: int
    sql_server: str
    sql_database: str
    weights_container: str
    model_weights_blob_path: str
    score_thresh: float
    sql_username: Optional[str] = None
    sql_password: Optional[str] = None
    storage_connection_string: Optional[str] = None

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        required_vars = [
            "STORAGE_ACCOUNT_NAME",
            "BIRD_IMAGES_CONTAINER",
            "PROCESSED_CONTAINER",
            "FAILED_CONTAINER",
            "SQL_SERVER",
            "SQL_DATABASE",
            "WEIGHTS_CONTAINER",
            "MODEL_WEIGHTS_BLOB_PATH",
        ]

        missing = [v for v in required_vars if not os.environ.get(v)]
        if missing:
            raise ValueError(f"Missing required environment variables: {missing}")

        return cls(
            storage_account_name=os.environ["STORAGE_ACCOUNT_NAME"],
            bird_images_container=os.environ["BIRD_IMAGES_CONTAINER"],
            processed_container=os.environ["PROCESSED_CONTAINER"],
            failed_container=os.environ["FAILED_CONTAINER"],
            max_images_per_run=int(os.environ.get("MAX_IMAGES_PER_RUN", MAX_IMAGES_PER_RUN)),
            sql_server=os.environ["SQL_SERVER"],
            sql_database=os.environ["SQL_DATABASE"],
            weights_container=os.environ["WEIGHTS_CONTAINER"],
            model_weights_blob_path=os.environ["MODEL_WEIGHTS_BLOB_PATH"],
            score_thresh=float(os.environ.get("SCORE_THRESH_TEST", DEFAULT_SCORE_THRESH)),
            sql_username=os.environ.get("SQL_USERNAME"),
            sql_password=os.environ.get("SQL_PASSWORD"),
            storage_connection_string=os.environ.get("AZURE_STORAGE_CONNECTION_STRING"),
        )


@dataclass
class Detection:
    """Single detection result with normalized coordinates (0-1 range)."""

    class_id: int
    confidence: float
    timestamp: datetime
    feeder_id: str
    image_name: str
    x1: float  # normalized x1 coordinate (0-1)
    y1: float  # normalized y1 coordinate (0-1)
    x2: float  # normalized x2 coordinate (0-1)
    y2: float  # normalized y2 coordinate (0-1)


def get_blob_service_client(config: Config) -> BlobServiceClient:
    """
    Create BlobServiceClient with auto-detected authentication.

    Uses connection string if AZURE_STORAGE_CONNECTION_STRING is set,
    otherwise falls back to DefaultAzureCredential (Managed Identity).
    """
    if config.storage_connection_string:
        logger.info("Using connection string for Blob Storage authentication")
        return BlobServiceClient.from_connection_string(config.storage_connection_string)

    logger.info("Using DefaultAzureCredential for Blob Storage authentication")
    account_url = f"https://{config.storage_account_name}.blob.core.windows.net"
    credential = DefaultAzureCredential(exclude_interactive_browser_credential=True)
    return BlobServiceClient(account_url=account_url, credential=credential)


def get_sql_connection(config: Config) -> pyodbc.Connection:
    """
    Create SQL connection with auto-detected authentication.

    Uses SQL auth if SQL_USERNAME exists, otherwise uses Entra auth
    with access token from DefaultAzureCredential.
    """
    driver = "{ODBC Driver 18 for SQL Server}"
    server = config.sql_server
    database = config.sql_database

    if config.sql_username:
        logger.info("Using SQL authentication")
        conn_str = (
            f"DRIVER={driver};"
            f"SERVER={server};"
            f"DATABASE={database};"
            f"UID={config.sql_username};"
            f"PWD={config.sql_password};"
            "Encrypt=yes;"
            "TrustServerCertificate=no;"
        )
        return pyodbc.connect(conn_str)

    logger.info("Using Entra authentication with access token")
    import struct
    credential = DefaultAzureCredential(exclude_interactive_browser_credential=True)
    token = credential.get_token("https://database.windows.net/.default").token
    token_bytes = token.encode("utf-16-le")
    # SQL_COPT_SS_ACCESS_TOKEN (1256) requires: 4-byte LE length prefix + token bytes
    token_struct = struct.pack("<I", len(token_bytes)) + token_bytes

    conn_str = (
        f"DRIVER={driver};"
        f"SERVER={server};"
        f"DATABASE={database};"
        "Encrypt=yes;"
        "TrustServerCertificate=no;"
    )

    return pyodbc.connect(conn_str, attrs_before={1256: token_struct})


def connect_with_retry(config: Config) -> pyodbc.Connection:
    """Connect to SQL with exponential backoff retry for auto-paused databases."""
    last_error = None

    for attempt in range(DB_MAX_RETRIES):
        try:
            conn = get_sql_connection(config)
            # Test the connection
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.close()
            logger.info("Successfully connected to database")
            return conn
        except pyodbc.Error as e:
            last_error = e
            delay = DB_RETRY_DELAY_BASE ** (attempt + 1)
            logger.warning(
                f"Database connection attempt {attempt + 1}/{DB_MAX_RETRIES} failed: {e}. "
                f"Retrying in {delay}s..."
            )
            time.sleep(delay)

    raise RuntimeError(f"Failed to connect to database after {DB_MAX_RETRIES} attempts: {last_error}")


def download_model_weights(blob_service_client: BlobServiceClient, config: Config) -> str:
    """Download model weights from blob storage to a temp file."""
    logger.info(f"Downloading model weights from {config.weights_container}/{config.model_weights_blob_path}")

    container_client = blob_service_client.get_container_client(config.weights_container)
    blob_client = container_client.get_blob_client(config.model_weights_blob_path)

    # Download to temp file
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pth")
    with open(temp_file.name, "wb") as f:
        download_stream = blob_client.download_blob()
        f.write(download_stream.readall())

    logger.info(f"Model weights downloaded to {temp_file.name}")
    return temp_file.name


def setup_predictor(weights_path: str, score_thresh: float) -> DefaultPredictor:
    """Configure and create Detectron2 predictor with Faster R-CNN R50-FPN."""
    logger.info("Setting up Detectron2 predictor")

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))

    # Model settings
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = NUM_CLASSES
    cfg.MODEL.WEIGHTS = weights_path
    cfg.MODEL.DEVICE = "cpu"

    # Test-time resize settings (match training defaults)
    cfg.INPUT.MIN_SIZE_TEST = MIN_SIZE_TEST
    cfg.INPUT.MAX_SIZE_TEST = MAX_SIZE_TEST

    # Score threshold
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_thresh

    predictor = DefaultPredictor(cfg)
    logger.info(f"Predictor ready (score_thresh={score_thresh}, num_classes={NUM_CLASSES})")
    return predictor


def extract_feeder_id(image_name: str) -> str:
    """
    Extract feeder ID (UUID) from image name.

    Expected format: {uuid}_{date}_{time}.jpg
    Example: 93bcc3a3-9014-40ed-bc29-f79ab7fceeee_20251201_094057.jpg
    """
    # Take everything before the first underscore followed by digits
    parts = image_name.split("_")
    if len(parts) >= 1:
        potential_uuid = parts[0]
        try:
            # Validate it's a proper UUID
            uuid.UUID(potential_uuid)
            return potential_uuid
        except ValueError:
            pass

    raise ValueError(f"Cannot extract feeder_id from image name: {image_name}")


def extract_timestamp_from_filename(image_name: str) -> Optional[datetime]:
    """
    Extract timestamp from image filename.

    Expected format: {uuid}_{YYYYMMDD}_{HHMMSS}.jpg
    Example: 93bcc3a3-9014-40ed-bc29-f79ab7fceeee_20251201_094057.jpg
    """
    import re

    # Match pattern: uuid_YYYYMMDD_HHMMSS
    pattern = r"_([0-9]{8})_([0-9]{6})\."
    match = re.search(pattern, image_name)
    if match:
        date_str = match.group(1)
        time_str = match.group(2)
        try:
            return datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M%S")
        except ValueError:
            pass
    return None


def list_date_prefixes(container_client: ContainerClient) -> list[str]:
    """
    List top-level date prefixes (YYYY-MM-DD/) sorted chronologically.

    Uses walk_blobs with delimiter to get directory-like prefixes.
    """
    prefixes = set()

    for item in container_client.walk_blobs(delimiter="/"):
        if item.name.endswith("/"):
            # This is a prefix (virtual directory)
            prefix = item.name
            # Validate it looks like a date folder
            folder_name = prefix.rstrip("/")
            if len(folder_name) == 10 and folder_name[4] == "-" and folder_name[7] == "-":
                prefixes.add(prefix)

    # Sort lexicographically (works for YYYY-MM-DD format)
    sorted_prefixes = sorted(prefixes)
    logger.info(f"Found {len(sorted_prefixes)} date folders")
    return sorted_prefixes


def list_blobs_for_processing(
    container_client: ContainerClient, max_count: int
) -> Iterator[tuple[str, dict, Optional[datetime]]]:
    """
    List blobs to process in chronological order by date folder.

    Yields (blob_name, metadata, last_modified) tuples up to max_count.
    """
    date_prefixes = list_date_prefixes(container_client)
    count = 0

    for prefix in date_prefixes:
        if count >= max_count:
            break

        logger.info(f"Processing date folder: {prefix}")

        for blob in container_client.list_blobs(name_starts_with=prefix, include=["metadata"]):
            if count >= max_count:
                break

            # Skip non-image files
            if not blob.name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            yield blob.name, blob.metadata or {}, blob.last_modified
            count += 1

    logger.info(f"Listed {count} blobs for processing")


def run_inference(predictor: DefaultPredictor, image_path: str) -> tuple[list[tuple[int, float, float, float, float, float]], int, int, float]:
    """
    Run Detectron2 inference on an image.

    Returns (detections, image_width, image_height, inference_seconds) where detections are
    list of (class_id, confidence, x1_norm, y1_norm, x2_norm, y2_norm) tuples
    with normalized coordinates in 0-1 range.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    image_height, image_width = image.shape[:2]
    
    t0 = time.perf_counter()
    outputs = predictor(image)
    inference_seconds = time.perf_counter() - t0
    instances = outputs["instances"].to("cpu")

    results = []
    pred_classes = instances.pred_classes.numpy()
    scores = instances.scores.numpy()
    boxes = instances.pred_boxes.tensor.numpy()

    for class_id, score, box in zip(pred_classes, scores, boxes):
        x1, y1, x2, y2 = box
        # Normalize coordinates to 0-1 range
        x1_norm = max(0.0, min(1.0, float(x1) / image_width))
        y1_norm = max(0.0, min(1.0, float(y1) / image_height))
        x2_norm = max(0.0, min(1.0, float(x2) / image_width))
        y2_norm = max(0.0, min(1.0, float(y2) / image_height))
        
        results.append((int(class_id), float(score), x1_norm, y1_norm, x2_norm, y2_norm))

    return results, image_width, image_height, inference_seconds


def create_labels_content(detections: list[Detection]) -> str:
    """
    Create YOLO format labels file content from detections.
    
    YOLO format: <class_id> <x_center> <y_center> <width> <height>
    All values already normalized to 0-1 range.
    
    Args:
        detections: List of Detection objects with normalized coordinates
    
    Returns:
        String content for the labels file, one detection per line
    """
    if not detections:
        return ""
    
    lines = []
    for det in detections:
        # Convert normalized box coordinates to YOLO format (center + width/height)
        # det.x1, det.y1, det.x2, det.y2 are already normalized (0-1)
        x_center = (det.x1 + det.x2) / 2.0
        y_center = (det.y1 + det.y2) / 2.0
        width = det.x2 - det.x1
        height = det.y2 - det.y1
        
        # Ensure values are in valid range
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        width = max(0.0, min(1.0, width))
        height = max(0.0, min(1.0, height))
        
        # Format: class x_center y_center width height
        lines.append(f"{det.class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    return "\n".join(lines)


def insert_detections_batch(
    conn: pyodbc.Connection, detections: list[Detection]
) -> None:
    """
    Insert detections into database with idempotency.

    Uses staging table with fast_executemany for bulk insert,
    then calls stored procedure for MERGE operation.
    """
    if not detections:
        return

    cursor = conn.cursor()
    cursor.fast_executemany = True

    # Bulk insert into staging table
    insert_staging_sql = """
    INSERT INTO dbo.detectionsStaging (class, confidence, timestamp, feederID, imageName, x1, y1, x2, y2)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    staging_data = [
        (
            detection.class_id,
            detection.confidence,
            detection.timestamp,
            detection.feeder_id,
            detection.image_name,
            detection.x1,
            detection.y1,
            detection.x2,
            detection.y2,
        )
        for detection in detections
    ]

    cursor.executemany(insert_staging_sql, staging_data)
    
    # Call stored procedure for MERGE
    # Note: Stored procedure should NOT use BEGIN/COMMIT TRANSACTION
    # The connection's implicit transaction will handle it
    cursor.execute("EXEC dbo.MergeDetectionsFromStaging")
    
    # Commit the entire transaction (staging inserts + merge + truncate)
    conn.commit()
    
    cursor.close()
    logger.info(f"Inserted/merged {len(detections)} detections")


COPY_MAX_WAIT_SECONDS = 60
COPY_POLL_INTERVAL_BASE = 0.5


def move_blob(
    blob_service_client: BlobServiceClient,
    source_container: str,
    dest_container: str,
    blob_name: str,
    new_status: Optional[str] = None,
    detections: Optional[list[Detection]] = None,
) -> None:
    """
    Move blob from source to destination container (copy + delete).
    
    Args:
        new_status: If provided, sets the 'Status' metadata on the destination blob.
        detections: If provided, creates a labels file (.txt) next to the image.
    """
    source_blob = blob_service_client.get_blob_client(source_container, blob_name)
    dest_blob = blob_service_client.get_blob_client(dest_container, blob_name)

    # Copy blob to destination
    dest_blob.start_copy_from_url(source_blob.url)

    # Wait for copy to complete with exponential backoff
    start_time = time.time()
    poll_interval = COPY_POLL_INTERVAL_BASE
    
    while True:
        props = dest_blob.get_blob_properties()
        copy_status = props.copy.status if props.copy else None
        
        if copy_status == "success":
            break
        elif copy_status == "failed":
            error_desc = props.copy.status_description if props.copy else "Unknown error"
            raise RuntimeError(f"Blob copy failed: {error_desc}")
        elif copy_status == "aborted":
            raise RuntimeError("Blob copy was aborted")
        elif copy_status == "pending":
            elapsed = time.time() - start_time
            if elapsed > COPY_MAX_WAIT_SECONDS:
                # Abort the copy operation
                try:
                    dest_blob.abort_copy(props.copy.id)
                except Exception:
                    pass
                raise RuntimeError(f"Blob copy timed out after {COPY_MAX_WAIT_SECONDS}s")
            
            time.sleep(poll_interval)
            poll_interval = min(poll_interval * 2, 5)  # Cap at 5 seconds
        else:
            # No copy status means copy completed synchronously
            break

    # Update metadata if new_status is provided
    if new_status:
        try:
            # Get existing metadata and update Status
            props = dest_blob.get_blob_properties()
            metadata = props.metadata or {}
            metadata['Status'] = new_status
            dest_blob.set_blob_metadata(metadata)
            logger.debug(f"Updated blob metadata: Status={new_status}")
        except Exception as e:
            logger.warning(f"Failed to update blob metadata: {e}")

    # Create labels file if detections are provided
    if detections:
        try:
            # Create labels file name (same as image but with .txt extension)
            base_name = os.path.splitext(blob_name)[0]
            labels_blob_name = f"{base_name}.txt"
            
            # Generate YOLO format labels content
            labels_content = create_labels_content(detections)
            
            # Upload labels file to destination container
            labels_blob = blob_service_client.get_blob_client(dest_container, labels_blob_name)
            labels_blob.upload_blob(labels_content, overwrite=True)
            logger.debug(f"Created labels file: {labels_blob_name} ({len(detections)} detections)")
        except Exception as e:
            logger.warning(f"Failed to create labels file for {blob_name}: {e}")

    # Delete source blob only after successful copy
    source_blob.delete_blob()
    logger.debug(f"Moved blob {blob_name} from {source_container} to {dest_container}")


def process_single_image(
    blob_service_client: BlobServiceClient,
    config: Config,
    predictor: DefaultPredictor,
    blob_name: str,
    metadata: dict,
    blob_last_modified: Optional[datetime] = None,
) -> tuple[list[Detection], float, float]:
    """
    Process a single image: download, run inference, return detections.

    Returns (detections, inference_seconds, blob_download_seconds).
    Does NOT move blobs or write to DB - caller handles that.
    """
    container_client = blob_service_client.get_container_client(config.bird_images_container)
    blob_client = container_client.get_blob_client(blob_name)

    # Extract image name (without folder prefix)
    image_name = os.path.basename(blob_name)

    # Extract feeder ID from image name
    feeder_id = extract_feeder_id(image_name)

    # Get capture timestamp (priority: filename > metadata > blob last_modified > now)
    timestamp = extract_timestamp_from_filename(image_name)
    
    if timestamp is None:
        capture_time_str = metadata.get("CaptureTime")
        if capture_time_str:
            for fmt in ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y%m%d_%H%M%S"]:
                try:
                    timestamp = datetime.strptime(capture_time_str, fmt)
                    break
                except ValueError:
                    continue
    
    if timestamp is None and blob_last_modified:
        timestamp = blob_last_modified
        logger.debug(f"Using blob last_modified for timestamp: {blob_name}")
    
    if timestamp is None:
        logger.warning(f"No timestamp found for {blob_name}, using current time")
        timestamp = datetime.utcnow()

    # Download image to temp file
    t_dl = time.perf_counter()
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(blob_name)[1]) as tmp:
        download_stream = blob_client.download_blob()
        tmp.write(download_stream.readall())
        temp_path = tmp.name
    blob_download_seconds = time.perf_counter() - t_dl

    try:
        # Run inference (returns normalized coordinates + inference time)
        inference_results, image_width, image_height, inference_seconds = run_inference(predictor, temp_path)

        # Create Detection objects with normalized coordinates
        detections = [
            Detection(
                class_id=class_id,
                confidence=confidence,
                timestamp=timestamp,
                feeder_id=feeder_id,
                image_name=image_name,
                x1=x1,  # already normalized
                y1=y1,  # already normalized
                x2=x2,  # already normalized
                y2=y2,  # already normalized
            )
            for class_id, confidence, x1, y1, x2, y2 in inference_results
        ]

        return detections, inference_seconds, blob_download_seconds

    finally:
        # Clean up temp file
        try:
            os.unlink(temp_path)
        except Exception:
            pass


def main() -> int:
    """Main entry point for the batch inference pipeline."""
    logger.info("Starting batch inference pipeline")
    logger.info("Image version: 1.9.0")  # Update this version as needed for tracking


    # Load configuration
    try:
        config = Config.from_env()
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        return 1

    logger.info(f"Confidence threshold: {config.score_thresh}")

    # Initialize blob service client
    blob_service_client = get_blob_service_client(config)

    # Test blob storage connection
    try:
        container_client = blob_service_client.get_container_client(config.bird_images_container)
        container_client.get_container_properties()
        logger.info(f"Connected to blob container: {config.bird_images_container}")
    except Exception as e:
        logger.error(f"Failed to connect to blob storage: {e}")
        return 1

    # Download model weights
    try:
        weights_path = download_model_weights(blob_service_client, config)
    except Exception as e:
        logger.error(f"Failed to download model weights: {e}")
        return 1

    # Setup predictor (load model once)
    try:
        predictor = setup_predictor(weights_path, config.score_thresh)
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return 1

    # Connect to database with retry
    try:
        conn = connect_with_retry(config)
    except Exception as e:
        logger.error(f"Failed to connect to database: {e}")
        return 1

    # Process images
    processed_count = 0
    failed_count = 0
    inference_time_total = 0.0
    blob_time_total = 0.0
    db_time_total = 0.0

    try:
        for blob_name, metadata, last_modified in list_blobs_for_processing(container_client, config.max_images_per_run):
            logger.info(f"Processing: {blob_name}")

            try:
                # Process image and get detections + timing
                detections, inf_secs, dl_secs = process_single_image(
                    blob_service_client, config, predictor, blob_name, metadata, last_modified
                )
                inference_time_total += inf_secs
                blob_time_total += dl_secs

                # Insert detections to database with retry
                if detections:
                    t_db = time.perf_counter()
                    for attempt in range(DB_MAX_RETRIES):
                        try:
                            insert_detections_batch(conn, detections)
                            break
                        except pyodbc.Error as e:
                            # Check if it's a duplicate key error (idempotency - already processed)
                            error_code = e.args[0] if e.args else None
                            if error_code == '23000' and 'UQ_Detections' in str(e):
                                logger.info(f"Detections already exist for {blob_name}, skipping insert (idempotent)")
                                break
                            
                            if attempt < DB_MAX_RETRIES - 1:
                                delay = DB_RETRY_DELAY_BASE ** (attempt + 1)
                                logger.warning(f"DB write failed, retrying in {delay}s: {e}")
                                time.sleep(delay)
                                # Reconnect
                                try:
                                    conn.close()
                                except Exception:
                                    pass
                                conn = connect_with_retry(config)
                            else:
                                raise
                    db_time_total += time.perf_counter() - t_db

                # Move to processed container (only after successful DB commit)
                t_blob_move = time.perf_counter()
                move_blob(
                    blob_service_client,
                    config.bird_images_container,
                    config.processed_container,
                    blob_name,
                    new_status="processed",
                    detections=detections if detections else None,
                )
                blob_time_total += time.perf_counter() - t_blob_move

                processed_count += 1
                logger.info(f"Successfully processed: {blob_name} ({len(detections)} detections)")

            except Exception as e:
                logger.error(f"Failed to process {blob_name}: {e}")

                # Move to failed container
                try:
                    t_blob_fail = time.perf_counter()
                    move_blob(
                        blob_service_client,
                        config.bird_images_container,
                        config.failed_container,
                        blob_name,
                        new_status="failed",
                        detections=detections if 'detections' in locals() else None,
                    )
                    blob_time_total += time.perf_counter() - t_blob_fail
                except Exception as move_error:
                    logger.error(f"Failed to move blob to failed container: {move_error}")

                failed_count += 1

    finally:
        # Cleanup
        try:
            conn.close()
        except Exception:
            pass

        try:
            os.unlink(weights_path)
        except Exception:
            pass

        # Close blob service client to release connection pool threads
        try:
            blob_service_client.close()
        except Exception:
            pass

    # Print performance summary
    logger.info("--- Performance Summary ---")
    logger.info(f"blob_interaction_total:     {blob_time_total:.2f}s")
    logger.info(f"database_interaction_total: {db_time_total:.2f}s")
    logger.info(f"inference_total:            {inference_time_total:.2f}s")
    if processed_count > 0 and inference_time_total > 0:
        inference_avg = inference_time_total / processed_count
        fps = processed_count / inference_time_total
        logger.info(f"inference_avg:              {inference_avg:.4f}s/image")
        logger.info(f"Inference FPS:              {fps:.2f}")
    logger.info(f"Pipeline complete. Processed: {processed_count}, Failed: {failed_count}")

    # Flush streams to ensure clean termination signal for container jobs
    sys.stdout.flush()
    sys.stderr.flush()

    # Exit with error if no images were processed and there were failures
    if processed_count == 0 and failed_count > 0:
        os._exit(1)

    # Hard exit to ensure container terminates (bypasses lingering SDK threads)
    os._exit(0)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception:
        code = 1
        raise
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
