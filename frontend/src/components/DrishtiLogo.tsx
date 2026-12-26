import React from 'react';

interface LogoProps {
  className?: string;
}

/**
 * Original DRISHTI emblem combining:
 * - Outer Eye silhouette (vision & surveillance intelligence)
 * - Perspective Road lanes inside the iris
 * - Curved Trajectory & safety waypoint node
 */
export const DrishtiLogo: React.FC<LogoProps> = ({ className = 'w-9 h-9' }) => (
  <svg
    viewBox="0 0 64 64"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    className={className}
    aria-label="DRISHTI Logo"
  >
    {/* Outer protective iris/eye contour */}
    <path
      d="M6 32C13.5 18.5 22.8 13 32 13C41.2 13 50.5 18.5 58 32C50.5 45.5 41.2 51 32 51C22.8 51 13.5 45.5 6 32Z"
      fill="#132454"
      stroke="#0D9488"
      strokeWidth="2.5"
      strokeLinejoin="round"
    />
    {/* Circular iris ring */}
    <circle cx="32" cy="32" r="14" fill="#0B1739" stroke="#2563EB" strokeWidth="2" />
    {/* Perspective road corridor */}
    <path d="M23 44L29.5 22H34.5L41 44H23Z" fill="#1E293B" />
    <path d="M32 23V43" stroke="#E2E8F0" strokeWidth="1.6" strokeDasharray="3 2.5" strokeLinecap="round" />
    {/* Trajectory curve & predictive waypoint */}
    <path
      d="M17 38C22 29 29 26 39 27"
      stroke="#14B8A6"
      strokeWidth="2.4"
      strokeLinecap="round"
    />
    <circle cx="40" cy="27" r="3.2" fill="#F59E0B" stroke="#FFFFFF" strokeWidth="1.2" />
  </svg>
);
