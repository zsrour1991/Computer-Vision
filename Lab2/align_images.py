import numpy as np
import cv2 
import imutils

def align_images(image, template, maxFeatures=500, keepPercent=0.2, debug=False):
    # convert both the input image and template to grayscale
    imageGray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    templateGray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

    # detect ORB keypoints and descriptors in the images
    orb = cv2.ORB_create(maxFeatures)
    (kpsA, descsA) = orb.detectAndCompute(imageGray, None)
    (kpsB, descsB) = orb.detectAndCompute(templateGray, None)

    # match the features using a brute-force matcher
    method = cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING
    matcher = cv2.DescriptorMatcher_create(method)
    matches = matcher.match(descsA, descsB, None)

    # sort the matches by their distance (the smaller the distance, the better the match)
    matches = sorted(matches, key=lambda x: x.distance)

    # keep only the top matches based on the keepPercent parameter
    keep = int(len(matches) * keepPercent)
    matches = matches[:keep]

    if debug:
        # draw the top matches on the images
        matchedVis = cv2.drawMatches(image, kpsA, template, kpsB, matches, None)
        matchedVis = imutils.resize(matchedVis, width=1000)
        cv2.imshow("Matched Keypoints", matchedVis)
        cv2.waitKey(0)

    # extract the matched keypoints from both images
    # hon 3mlna two matrix (2*2) fadyin n7na bdna n3abiyon
    ptsA = np.zeros((len(matches), 2), dtype="float")
    ptsB = np.zeros((len(matches), 2), dtype="float")
    # hon 3abayna l ptsA w ptsB b l keypoints matched
    for (i, m) in enumerate(matches):
        ptsA[i] = kpsA[m.queryIdx].pt
        ptsB[i] = kpsB[m.trainIdx].pt

    # compute the homography matrix to align the images
    (H, mask) = cv2.findHomography(ptsA, ptsB, method=cv2.RANSAC)
    (h,w) = template.shape[:2]

    # apply the homography to warp the input image to align with the template
    alignedImage = cv2.warpPerspective(image, H, (w, h))

    return alignedImage

image=cv2.imread("image.jpg")
template=cv2.imread("main.png")
print("aligning images...")
aligned=align_images(image,template,debug=True)

print("Aligning images...")

aligned = imutils.resize(aligned, width=700)
template = imutils.resize(template, width=700)

stacked = np.hstack([aligned, template])

overlay = aligned.copy()
output = template.copy()
cv2.addWeighted(overlay, 0.5, output, 0.5, 0, output)
cv2.imshow("Aligned Image Stacked", stacked)
cv2.imshow("Aligned Image Overlay", output)
cv2.waitKey(0)