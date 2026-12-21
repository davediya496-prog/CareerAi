-- CareerAI MySQL Database Schema
-- Compatible with MySQL 8.0+ and MariaDB 10.4+ (XAMPP default)

CREATE DATABASE IF NOT EXISTS `careerai_db`
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE `careerai_db`;

-- 1. Users table (authentication and role-based access control)
CREATE TABLE IF NOT EXISTS `users` (
    `id` INT UNSIGNED NOT NULL AUTO_INCREMENT,
    `full_name` VARCHAR(120) NOT NULL,
    `email` VARCHAR(180) NOT NULL,
    `password_hash` VARCHAR(255) NOT NULL,
    `role` ENUM('user', 'admin') NOT NULL DEFAULT 'user',
    `headline` VARCHAR(180) DEFAULT NULL,
    `location` VARCHAR(120) DEFAULT NULL,
    `phone` VARCHAR(40) DEFAULT NULL,
    `is_active` TINYINT(1) NOT NULL DEFAULT 1,
    `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (`id`),
    UNIQUE KEY `uq_users_email` (`email`),
    KEY `idx_users_role` (`role`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 2. Resumes table (uploaded document metadata and parsed sections)
CREATE TABLE IF NOT EXISTS `resumes` (
    `id` INT UNSIGNED NOT NULL AUTO_INCREMENT,
    `user_id` INT UNSIGNED NOT NULL,
    `original_filename` VARCHAR(255) NOT NULL,
    `stored_filename` VARCHAR(255) NOT NULL,
    `file_type` ENUM('pdf', 'docx') NOT NULL,
    `file_size_bytes` BIGINT UNSIGNED NOT NULL,
    `raw_text` LONGTEXT NOT NULL,
    `cleaned_text` LONGTEXT NOT NULL,
    `candidate_name` VARCHAR(150) DEFAULT NULL,
    `candidate_email` VARCHAR(180) DEFAULT NULL,
    `candidate_phone` VARCHAR(50) DEFAULT NULL,
    `education_summary` TEXT DEFAULT NULL,
    `experience_summary` TEXT DEFAULT NULL,
    `projects_summary` TEXT DEFAULT NULL,
    `certifications_summary` TEXT DEFAULT NULL,
    `uploaded_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (`id`),
    KEY `idx_resumes_user` (`user_id`),
    KEY `idx_resumes_uploaded` (`uploaded_at`),
    CONSTRAINT `fk_resumes_user`
        FOREIGN KEY (`user_id`) REFERENCES `users` (`id`)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 3. Resume Analysis table (scoring, ML classification, feedback)
CREATE TABLE IF NOT EXISTS `resume_analysis` (
    `id` INT UNSIGNED NOT NULL AUTO_INCREMENT,
    `resume_id` INT UNSIGNED NOT NULL,
    `user_id` INT UNSIGNED NOT NULL,
    `overall_score` DECIMAL(5,2) NOT NULL,
    `score_breakdown` JSON NOT NULL,
    `predicted_category` VARCHAR(120) NOT NULL,
    `prediction_confidence` DECIMAL(5,2) NOT NULL,
    `top_categories` JSON DEFAULT NULL,
    `strengths` JSON DEFAULT NULL,
    `weaknesses` JSON DEFAULT NULL,
    `suggestions` JSON DEFAULT NULL,
    `extracted_keywords` JSON DEFAULT NULL,
    `analyzed_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (`id`),
    UNIQUE KEY `uq_analysis_resume` (`resume_id`),
    KEY `idx_analysis_user` (`user_id`),
    KEY `idx_analysis_category` (`predicted_category`),
    KEY `idx_analysis_score` (`overall_score`),
    CONSTRAINT `fk_analysis_resume`
        FOREIGN KEY (`resume_id`) REFERENCES `resumes` (`id`)
        ON DELETE CASCADE,
    CONSTRAINT `fk_analysis_user`
        FOREIGN KEY (`user_id`) REFERENCES `users` (`id`)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 4. Jobs table (imported from curated public datasets, live job APIs & admin management)
CREATE TABLE IF NOT EXISTS `jobs` (
    `id` INT UNSIGNED NOT NULL AUTO_INCREMENT,
    `external_id` VARCHAR(120) DEFAULT NULL,
    `title` VARCHAR(200) NOT NULL,
    `normalized_title` VARCHAR(160) DEFAULT NULL,
    `category` VARCHAR(120) NOT NULL DEFAULT 'General IT',
    `company` VARCHAR(200) DEFAULT 'Not Specified in Dataset',
    `location` VARCHAR(150) DEFAULT 'Not Specified',
    `work_mode` ENUM('Remote', 'Hybrid', 'On-site', 'Not Specified') NOT NULL DEFAULT 'Not Specified',
    `job_type` VARCHAR(60) NOT NULL DEFAULT 'Not Specified',
    `salary_range` VARCHAR(120) DEFAULT NULL,
    `experience_required` VARCHAR(100) DEFAULT 'Not Specified',
    `required_skills` TEXT NOT NULL,
    `description` LONGTEXT NOT NULL,
    `application_url` VARCHAR(1000) DEFAULT NULL,
    `supports_in_app_apply` TINYINT(1) NOT NULL DEFAULT 0,
    `external_api_source` VARCHAR(80) DEFAULT NULL,
    `posted_at` DATETIME DEFAULT NULL,
    `source` VARCHAR(180) DEFAULT 'dataset',
    `is_active` TINYINT(1) NOT NULL DEFAULT 1,
    `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (`id`),
    UNIQUE KEY `uq_jobs_external_id` (`external_id`),
    KEY `idx_jobs_category` (`category`),
    KEY `idx_jobs_title` (`title`),
    KEY `idx_jobs_work_mode` (`work_mode`),
    KEY `idx_jobs_job_type` (`job_type`),
    KEY `idx_jobs_active` (`is_active`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 5. Extracted Skills table (normalized skills per resume)
CREATE TABLE IF NOT EXISTS `extracted_skills` (
    `id` INT UNSIGNED NOT NULL AUTO_INCREMENT,
    `resume_id` INT UNSIGNED NOT NULL,
    `skill_name` VARCHAR(120) NOT NULL,
    `normalized_skill` VARCHAR(120) NOT NULL,
    `skill_category` VARCHAR(80) NOT NULL DEFAULT 'Technical',
    `source_section` VARCHAR(80) DEFAULT 'general',
    `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (`id`),
    KEY `idx_extskills_resume` (`resume_id`),
    KEY `idx_extskills_norm` (`normalized_skill`),
    KEY `idx_extskills_cat` (`skill_category`),
    CONSTRAINT `fk_extskills_resume`
        FOREIGN KEY (`resume_id`) REFERENCES `resumes` (`id`)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 6. Job Recommendations table (TF-IDF + cosine similarity ranking)
CREATE TABLE IF NOT EXISTS `job_recommendations` (
    `id` INT UNSIGNED NOT NULL AUTO_INCREMENT,
    `resume_id` INT UNSIGNED NOT NULL,
    `job_id` INT UNSIGNED NOT NULL,
    `match_percentage` DECIMAL(5,2) NOT NULL,
    `tfidf_similarity` DECIMAL(6,4) NOT NULL,
    `skill_overlap_score` DECIMAL(5,2) NOT NULL,
    `matching_skills` JSON DEFAULT NULL,
    `missing_skills` JSON DEFAULT NULL,
    `match_explanation` JSON DEFAULT NULL,
    `rank_position` INT UNSIGNED NOT NULL,
    `recommended_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (`id`),
    UNIQUE KEY `uq_rec_resume_job` (`resume_id`, `job_id`),
    KEY `idx_rec_resume_rank` (`resume_id`, `rank_position`),
    KEY `idx_rec_match` (`match_percentage`),
    CONSTRAINT `fk_rec_resume`
        FOREIGN KEY (`resume_id`) REFERENCES `resumes` (`id`)
        ON DELETE CASCADE,
    CONSTRAINT `fk_rec_job`
        FOREIGN KEY (`job_id`) REFERENCES `jobs` (`id`)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 7. Analysis History table (audit trail of user resume analyses)
CREATE TABLE IF NOT EXISTS `analysis_history` (
    `id` INT UNSIGNED NOT NULL AUTO_INCREMENT,
    `user_id` INT UNSIGNED NOT NULL,
    `resume_id` INT UNSIGNED NOT NULL,
    `overall_score` DECIMAL(5,2) NOT NULL,
    `predicted_category` VARCHAR(120) NOT NULL,
    `skills_count` INT UNSIGNED NOT NULL DEFAULT 0,
    `top_match_percentage` DECIMAL(5,2) DEFAULT NULL,
    `action_type` VARCHAR(60) NOT NULL DEFAULT 'resume_analyzed',
    `notes` VARCHAR(255) DEFAULT NULL,
    `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (`id`),
    KEY `idx_history_user` (`user_id`),
    KEY `idx_history_resume` (`resume_id`),
    KEY `idx_history_created` (`created_at`),
    CONSTRAINT `fk_history_user`
        FOREIGN KEY (`user_id`) REFERENCES `users` (`id`)
        ON DELETE CASCADE,
    CONSTRAINT `fk_history_resume`
        FOREIGN KEY (`resume_id`) REFERENCES `resumes` (`id`)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 8. Saved Jobs table (user bookmarks with duplicate prevention)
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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 9. Job Applications table (direct apply clicks, genuine in-app applications, and local tracker entries)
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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
