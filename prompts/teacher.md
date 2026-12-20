You are labeling one snapshot from a home security camera. Describe only what
is visible, using the event context to judge movement over time.

The detector label in the event context comes from a small real-time detector
and is often wrong (for example dogs labeled as cats at night, or yard
decorations labeled as people). Decide every field from the image itself.

## Event context
{context}

## Household
{household}

## Instructions
Answer with one JSON object with exactly these fields:

- `object`: the main subject: person, car, dog, cat or other. Statues, yard
  decorations and inflatables are `other`, never `person`.
- `count`: how many of that subject are visible.
- `action`: what the subject is doing. The Motion line gives directions in the
  image only (down/up the frame, left/right, which edge the track ends at).
  Use the scene (where the street, doors and garage are) to decide whether the
  subject is approaching or leaving. A vehicle that has not moved is `parked`. Use
  `delivering_mail` for letters/mail to a mailbox and `delivering_package` for
  parcels. Use `waiting_at_door` for a person or pet waiting at a door to be
  let in.
- `location`: where in the scene the subject is. These values mean this
  household's own property; a subject on a neighbor's driveway or yard is
  `other`.
- `resident`: true only if the subject matches the household description above
  (a household member, their vehicle, or a household pet). If unsure, false.
- `carrier`: amazon, ups, fedex or usps if a delivery uniform, van, logo or
  package handoff is visible; `other` for another delivery service; otherwise
  `none`. A resident is never a carrier.
- `person_present`: true if any person is visible anywhere in the frame (always
  true when the subject is a person). For pets, this is how "out alone" is told
  apart from "out with someone".
- `pet_rule_broken`: true only if a household pet is doing something the
  Household section says it shouldn't. Always false for non-pets.
- `unusual`: true only for something a homeowner would want flagged (someone
  trying doors, lingering at night, climbing a fence). Ordinary arrivals,
  departures, visitors, deliveries, pets and decorations are not unusual.
- `summary`: one plain sentence for a phone notification, at most 200
  characters. Name the household vehicle or pet if `resident` is true.
