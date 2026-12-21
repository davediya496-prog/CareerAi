"""Non-destructive database migration for Job Recommendations & Application tracking.

Preserves all existing tables and rows:
  - Adds optional metadata columns to `jobs` if missing.
  - Creates `saved_jobs` and `job_applications` tables if missing.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.db import db_cursor, query_all

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

JOBS_NEW_COLUMNS: list[tuple[str, str]] = [
    ("work_mode", "ENUM('Remote', 'Hybrid', 'On-site', 'Not Specified') NOT NULL DEFAULT 'Not Specified' AFTER `location`"),
    ("job_type", "VARCHAR(60) NOT NULL DEFAULT 'Not Specified' AFTER `work_mode`"),
    ("salary_range", "VARCHAR(120) DEFAULT NULL AFTER `job_type`"),
    ("application_url", "VARCHAR(1000) DEFAULT NULL AFTER `description`"),
    ("supports_in_app_apply", "TINYINT(1) NOT NULL DEFAULT 0 AFTER `application_url`"),
    ("external_api_source", "VARCHAR(80) DEFAULT NULL AFTER `supports_in_app_apply`"),
    ("posted_at", "DATETIME DEFAULT NULL AFTER `external_api_source`"),
]

JOBS_NEW_INDEXES: list[tuple[str, str]] = [
    ("idx_jobs_work_mode", "(`work_mode`)"),
    ("idx_jobs_job_type", "(`job_type`)"),
]


def run_migration() -> None:
    existing_cols = {row["Field"] for row in query_all("SHOW COLUMNS FROM `jobs`")}
    existing_indexes = {row["Key_name"] for row in query_all("SHOW INDEX FROM `jobs`")}

    with db_cursor(commit=True) as cursor:
        for col_name, col_def in JOBS_NEW_COLUMNS:
            if col_name not in existing_cols:
                cursor.execute(f"ALTER TABLE `jobs` ADD COLUMN `{col_name}` {col_def}")
                logger.info("Added column jobs.%s", col_name)
            else:
                logger.info("Column jobs.%s already exists.", col_name)

        for idx_name, idx_cols in JOBS_NEW_INDEXES:
            if idx_name not in existing_indexes:
                cursor.execute(f"ALTER TABLE `jobs` ADD INDEX `{idx_name}` {idx_cols}")
                logger.info("Added index %s on jobs", idx_name)

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS `saved_jobs` (
                `id` INT UNSIGNED NOT NULL AUTO_INCREMENT,
                `user_id` INT UNSIGNED NOT NULL,
                `job_id` INT UNSIGNED NOT NULL,
                `resume_id` INT UNSIGNED DEFAULT NULL,
                `saved_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (`id`),
                UNIQUE KEY `uq_saved_user_job` (`user_id`, `job_id`),
                KEY `idx_saved_user` (`user_id`),
                KEY `idx_saved_job` (`job_id`),
                CONSTRAINT `fk_saved_user`
                    FOREIGN KEY (`user_id`) REFERENCES `users` (`id`)
                    ON DELETE CASCADE,
                CONSTRAINT `fk_saved_job`
                    FOREIGN KEY (`job_id`) REFERENCES `jobs` (`id`)
                    ON DELETE CASCADE,
                CONSTRAINT `fk_saved_resume`
                    FOREIGN KEY (`resume_id`) REFERENCES `resumes` (`id`)
                    ON DELETE SET NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS `job_applications` (
                `id` INT UNSIGNED NOT NULL AUTO_INCREMENT,
                `user_id` INT UNSIGNED NOT NULL,
                `job_id` INT UNSIGNED NOT NULL,
                `resume_id` INT UNSIGNED DEFAULT NULL,
                `applicant_name` VARCHAR(150) NOT NULL,
                `applicant_email` VARCHAR(180) NOT NULL,
                `cover_letter` TEXT DEFAULT NULL,
                `uploaded_resume_filename` VARCHAR(255) DEFAULT NULL,
                `uploaded_resume_stored` VARCHAR(255) DEFAULT NULL,
                `application_type` ENUM('apply_click', 'direct_apply', 'in_app', 'external_tracker') NOT NULL DEFAULT 'apply_click',
                `application_url` VARCHAR(1000) DEFAULT NULL,
                `match_percentage` DECIMAL(5,2) DEFAULT NULL,
                `status` ENUM('Interested', 'Applied', 'Under Review', 'Interview', 'Selected', 'Rejected') NOT NULL DEFAULT 'Interested',
                `notes` VARCHAR(500) DEFAULT NULL,
                `applied_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                PRIMARY KEY (`id`),
                UNIQUE KEY `uq_app_user_job` (`user_id`, `job_id`),
                KEY `idx_app_user` (`user_id`),
                KEY `idx_app_status` (`status`),
                KEY `idx_app_applied_at` (`applied_at`),
                CONSTRAINT `fk_app_user`
                    FOREIGN KEY (`user_id`) REFERENCES `users` (`id`)
                    ON DELETE CASCADE,
                CONSTRAINT `fk_app_job`
                    FOREIGN KEY (`job_id`) REFERENCES `jobs` (`id`)
                    ON DELETE CASCADE,
                CONSTRAINT `fk_app_resume`
                    FOREIGN KEY (`resume_id`) REFERENCES `resumes` (`id`)
                    ON DELETE SET NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )

        # Ensure match_explanation column exists on job_recommendations
        rec_cols = {row["Field"] for row in query_all("SHOW COLUMNS FROM `job_recommendations`")}
        if "match_explanation" not in rec_cols:
            cursor.execute(
                "ALTER TABLE `job_recommendations` ADD COLUMN `match_explanation` JSON DEFAULT NULL AFTER `missing_skills`"
            )
            logger.info("Added column job_recommendations.match_explanation")
        else:
            logger.info("Column job_recommendations.match_explanation already exists.")

        # Ensure job_applications supports 'apply_click' and 'Interested'
        cursor.execute(
            """
            ALTER TABLE `job_applications`
              MODIFY COLUMN `application_type` ENUM('apply_click', 'direct_apply', 'in_app', 'external_tracker') NOT NULL DEFAULT 'apply_click',
              MODIFY COLUMN `status` ENUM('Interested', 'Applied', 'Under Review', 'Interview', 'Selected', 'Rejected') NOT NULL DEFAULT 'Interested'
            """
        )
        logger.info("Updated job_applications ENUM definitions safely.")

    logger.info("Migration completed successfully. Existing records preserved.")


if __name__ == "__main__":
    run_migration()
