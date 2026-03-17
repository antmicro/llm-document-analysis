### Server API reference

The {{project}} server supports the following endpoints:

{{endpoints}}

The requests to `/session/*` go through middleware which validates the session, comparing the decoded JWT with the one stored at the server side.
